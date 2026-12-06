#!/usr/bin/env python3
"""Download pinned public checkpoints; never executes downloaded code or pickle."""
import concurrent.futures, hashlib, json, pathlib, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
SPECS = [
    dict(id='ct_fm', name='CT-FM feature extractor', revision='527b0d1c262b433396c85ff2de84c427b26945a1',
         url='https://huggingface.co/project-lighter/ct_fm_feature_extractor/resolve/527b0d1c262b433396c85ff2de84c427b26945a1/model.safetensors',
         filename='model.safetensors', expected_bytes=311116176,
         expected_sha256='b521ff13764ad0fce67f8ad2e5aa9ccc0823f69e4544b446581d8a2dee686215',
         license='Apache-2.0 model card; MIT source repository', source='https://huggingface.co/project-lighter/ct_fm_feature_extractor',
         architecture='3D SegResEncoder, 77M parameters; 512-channel final representation',
         pretraining='148,000 Imaging Data Commons CT volumes; broad anatomical coverage',
         overlap_warning='Public IDC pretraining may overlap RIDER, NLST or other evaluation collections. Treat public samples as engineering-only until overlap is resolved.'),
    dict(id='tangerine', name='TANGERINE chest CT encoder', revision='Zenodo record 18835750, v1.0',
         url='https://zenodo.org/api/records/18835750/files/tangerine.pth/content',
         filename='tangerine.pth', expected_bytes=1362743936,
         expected_md5='d594de5ec0f59c55a1c20ec9f6ad3bef',
         license='Zenodo weight record CC-BY-4.0; source/model card CC-BY-NC-4.0. Use noncommercial research until discrepancy is resolved.',
         source='https://zenodo.org/records/18835750', architecture='3D masked-autoencoder ViT-Large chest CT backbone',
         pretraining='98,588 CTs per primary paper: SUMMIT 12.3%, CT-RATE 47.0%, NLST-LSS 31.2%, plus other public datasets. Supplementary Data 1 also lists RIDER Lung CT (32 patients) and OSIC (160 patients); its total is 98,593, differing slightly from main text. Source model card incorrectly simplifies pretraining as private.',
         overlap_warning='CT-RATE, NLST-LSS, RIDER Lung CT, OSIC and LIDC-IDRI are known pretraining-seen distributions. Public random holdouts are not independent of foundation pretraining. Exact subject membership and further collection overlap must be audited before external validation claims.'),
    dict(id='swin_unetr_ssl', name='Swin UNETR self-supervised backbone baseline', revision='MONAI extra-test-data release 0.8.1, asset 66378902',
         url='https://github.com/Project-MONAI/MONAI-extra-test-data/releases/download/0.8.1/model_swinvit.pt',
         filename='model_swinvit.pt', expected_bytes=411162269,
         license='Apache-2.0 source repository; no separate checkpoint-specific license was identified in the linked release.',
         source='https://github.com/Project-MONAI/research-contributions/tree/main/SwinUNETR/Pretrain',
         architecture='3D Swin transformer SSL backbone; generic medical CT baseline, not a lung-specific foundation model',
         pretraining='Approximately 5,050 CTs from HNSCC, LUNA16, TCIA colonography, TCIA COVID19 and LIDC-IDRI',
         overlap_warning='LUNA16 derives from LIDC-IDRI. Those collections cannot be treated as unseen foundation pretraining data.')
]

def digests(path):
    sha, md5 = hashlib.sha256(), hashlib.md5()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            sha.update(block); md5.update(block)
    return sha.hexdigest(),md5.hexdigest()

def download(spec):
    entry=dict(spec); folder=ROOT/'models'/'pretrained'/spec['id'];folder.mkdir(parents=True,exist_ok=True)
    path=folder/spec['filename']; part=path.with_suffix(path.suffix+'.part')
    try:
        if not path.exists():
            request=urllib.request.Request(spec['url'],headers={'User-Agent':'lung-ct-research-model-acquisition/1.0'})
            with urllib.request.urlopen(request,timeout=90) as response, part.open('wb') as output:
                if 'text/html' in response.headers.get('Content-Type',''):
                    raise ValueError('Refusing HTML instead of a checkpoint')
                while block:=response.read(8*1024*1024): output.write(block)
            if part.stat().st_size!=spec['expected_bytes']:
                raise ValueError(f'Length mismatch: {part.stat().st_size} versus {spec["expected_bytes"]}')
            sha,md5=digests(part)
            if spec.get('expected_sha256') and sha!=spec['expected_sha256']:raise ValueError('SHA256 mismatch')
            if spec.get('expected_md5') and md5!=spec['expected_md5']:raise ValueError('MD5 mismatch')
            part.replace(path)
        sha,md5=digests(path)
        if path.stat().st_size!=spec['expected_bytes']:raise ValueError('Existing file length mismatch')
        if spec.get('expected_sha256') and sha!=spec['expected_sha256']:raise ValueError('Existing SHA256 mismatch')
        if spec.get('expected_md5') and md5!=spec['expected_md5']:raise ValueError('Existing MD5 mismatch')
        entry.update(status='downloaded_integrity_verified',path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha,md5=md5,
                     downloaded_at_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),clinical_use='research_only_not_validated')
    except Exception as exc:entry.update(status='download_failed',error=f'{type(exc).__name__}: {exc}')
    print(json.dumps({k:entry.get(k) for k in ['id','status','bytes','error']}),flush=True)
    return entry

if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool: results=list(pool.map(download,SPECS))
    target=ROOT/'metadata'/'model_registry.json';target.write_text(json.dumps({'models':results},indent=2)+'\n')
    raise SystemExit(0 if all(r['status']=='downloaded_integrity_verified' for r in results) else 1)
