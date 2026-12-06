"""Frozen-model stress verification; see protocol.md."""
import argparse
import copy
import fcntl
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'experiments/backbone_refinement')]
import raw_encoder_stress as st
import train_sinogram_denoiser as sd
import fewshot_adaptation as fs
from refine import prefix, embeddings, sha, v2

OUT = ROOT / 'results/refined_stress_v1'


def sources(fold):
    paths = [Path(__file__), Path(__file__).with_name('protocol.md'),
             ROOT / 'results/fewshot/draws.json',
             ROOT / f'results/raw_encoder_lomo12/fold{fold}.npz',
             ROOT / f'checkpoints/{fs.lomo.DENOISER}/fold{fold}.pt']
    for name in ('raw_encoder_stress.py', 'raw_backproject.py', 'train_raw_encoder_v2.py',
                 'train_sinogram_denoiser.py'):
        paths.append(ROOT / 'scripts' / name)
    paths.append(ROOT / 'experiments/backbone_refinement/refine.py')
    infos = []
    for draw in range(2):
        folder = ROOT / 'results/backbone_refinement_v1'
        if draw:
            folder = folder / 'draw1'
        info_path = folder / f'fold{fold}_training.json'
        info = json.loads(info_path.read_text())
        parent, refined = ROOT / info['parent'], folder / f'fold{fold}.pt'
        if sha(parent) != info['parent_sha256'] or sha(refined) != info['checkpoint_sha256']:
            raise ValueError('Checkpoint provenance mismatch')
        paths += [info_path, parent, refined]
        infos.append((info, parent, refined))
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}, infos


def validate(data, z, target):
    np.testing.assert_array_equal(data['z0'], z)
    np.testing.assert_array_equal(data['image_full'], target)
    for draw in range(2):
        for model in ('parent', 'refined'):
            for k, v in st.CONDITIONS:
                x = data[f'{model}_{draw}__{st.label(k, v)}']
                if x.shape != target.shape or not np.isfinite(x).all():
                    raise ValueError('Invalid prediction array')


@torch.inference_mode()
def run(part):
    OUT.mkdir(parents=True, exist_ok=True)
    guard = (OUT / f'part{part}.lock').open('a')
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fold = 10 + part // 2
    fingerprints, infos = sources(fold)
    manifest = OUT / f'part{part}_manifest.json'
    expected = {'part': part, 'fold': fold, 'sources': fingerprints}
    if manifest.exists() and json.loads(manifest.read_text()) != expected:
        raise ValueError('Source/protocol changed; use a new version')
    manifest.write_text(json.dumps(expected, indent=2) + '\n')
    design = json.loads((ROOT / 'results/fewshot/draws.json').read_text())[str(fold)]
    all_patients = sorted(design['common']['C'] + design['common']['L'])
    patients = all_patients[part % 2::2]
    for draw, (info, _, _) in enumerate(infos):
        if set(info['held_out']) != set(all_patients) or set(all_patients) & set(info['support']):
            raise ValueError('Support/evaluation overlap or cohort mismatch')
        if set(info['support']) != set(design['adapt'][f'10_{draw}']):
            raise ValueError('Support draw mismatch')
    with np.load(ROOT / f'results/raw_encoder_lomo12/fold{fold}.npz') as f:
        refs = {k: f[k] for k in ('patient', 'z0', 'image_full')}
    device = 'cuda:0'
    torch.set_num_threads(4)
    models = []
    for info, parent_path, refined_path in infos:
        parent = torch.load(parent_path, map_location='cpu', weights_only=True)
        refined = torch.load(refined_path, map_location='cpu', weights_only=True)
        changed = {k for k in parent if not torch.equal(parent[k], refined[k])}
        if changed != {f'net.layers.4.blocks.3.{k}' for k in info['update_l2_by_parameter']}:
            raise ValueError('Unexpected parameter changes')
        model = v2.Encoder(device).to(memory_format=torch.channels_last_3d).eval().requires_grad_(False)
        model.load_state_dict(parent)
        old = copy.deepcopy(model.net.layers[-1]['blocks'][-1])
        model.load_state_dict(refined)
        models.append((model, old))
    sd.CKPT = ROOT / 'checkpoints' / fs.lomo.DENOISER
    denoiser = sd.load(fold, device)
    folder = OUT / 'patients'
    folder.mkdir(exist_ok=True)
    checked = set()
    for patient in patients:
        mask = refs['patient'] == patient
        z0, target = refs['z0'][mask], refs['image_full'][mask]
        path = folder / f'{patient}.npz'
        if path.exists():
            with np.load(path) as data:
                validate(data, z0, target)
            continue
        result = {'z0': z0, 'image_full': target}
        geo = st.bp.Geometry(patient)
        z = geo.image_z[st.bp.valid_slices(geo)]
        full = np.load(st.bp.PAIR / patient / 'full_dose_projections.npy').astype(np.float32)
        low = np.load(st.bp.PAIR / patient / 'low_dose_projections.npy').astype(np.float32)
        for kind, value in st.CONDITIONS:
            condition = st.label(kind, value)
            if kind == 'dose':
                scale = 0 if value == 1 else st.noise_scale(patient, value)
                geometry, data = geo, full + scale * (low-full) if scale else full
            else:
                geometry, data = st.sparse(geo, value), np.ascontiguousarray(full[::value])
            volume = st.volume(geometry, sd.denoise_scan(denoiser, data, device), z, device)
            predictions = {(d, name): [] for d in range(2) for name in ('parent', 'refined')}
            for center in z0:
                x = st.slab(volume, z, center)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    for draw, (model, old) in enumerate(models):
                        hidden = prefix(model.net, x)
                        new = model.net.layers[-1]['blocks'][-1]
                        if draw not in checked:
                            torch.testing.assert_close(embeddings(new, hidden)[0], model(x)[0], atol=0, rtol=0)
                            checked.add(draw)
                        for name, block in (('parent', old), ('refined', new)):
                            predictions[draw, name].append(embeddings(block, hidden)[0].float().cpu().numpy()[0])
            for (draw, name), arrays in predictions.items():
                result[f'{name}_{draw}__{condition}'] = np.stack(arrays)
            del volume
        validate(result, z0, target)
        np.savez_compressed(path.with_suffix('.tmp.npz'), **result)
        path.with_suffix('.tmp.npz').replace(path)
        print(f'part {part} fold {fold} patient {patient} slabs {len(z0)} complete', flush=True)
    (OUT / f'part{part}.complete').write_text('complete\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--part', type=int, choices=range(4), required=True)
    run(parser.parse_args().part)
