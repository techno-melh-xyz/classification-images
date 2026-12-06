"""Prépare un pack de vecteurs Intel Image Classification pour le laboratoire MELH.
Aucune photo n'est incluse dans le pack. L'accès aux données ne confère pas un droit de redistribution.
"""
import argparse
import json
import random
import shutil
from pathlib import Path

CLASSES = [('buildings','Bâtiment'), ('forest','Forêt'), ('glacier','Glacier'),
           ('mountain','Montagne'), ('sea','Mer'), ('street','Rue')]
HANDLE = 'puneet6060/intel-image-classification'
EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}


def find_split(root, split):
    root = Path(root)
    candidates = [root / split / split, root / split]
    candidates += sorted(root.rglob(split))
    for p in candidates:
        if p.is_dir() and all((p / name).is_dir() for name, _ in CLASSES):
            return p
    raise FileNotFoundError(f'Dossier {split} contenant les six catégories introuvable dans {root}')


def images(folder):
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, help='Dossier Intel déjà téléchargé ou attaché au notebook')
    p.add_argument('--out', type=Path, default=Path('pack-intel'))
    p.add_argument('--train-per-class', type=int, default=2000, help='Plafond par classe (après réserve de validation)')
    p.add_argument('--validation-per-class', type=int, default=100)
    p.add_argument('--test-per-class', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', choices=['auto','cpu','cuda'], default='auto')
    a = p.parse_args(argv)
    if min(a.train_per_class,a.validation_per_class,a.test_per_class,a.batch_size)<1:
        p.error('Les tailles doivent être positives.')
    import numpy as np
    import torch
    from torch import nn
    from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
    from PIL import Image, ImageOps
    import onnx
    import onnxruntime as ort

    if a.dataset is None:
        import kagglehub
        a.dataset = Path(kagglehub.dataset_download(HANDLE))
    trainroot, testroot = find_split(a.dataset, 'seg_train'), find_split(a.dataset, 'seg_test')
    rng = random.Random(a.seed)
    selections = []
    for name, label in CLASSES:
        tr, te = images(trainroot / name), images(testroot / name)
        rng.shuffle(tr); rng.shuffle(te)
        if len(tr) <= a.validation_per_class or len(te) < a.test_per_class:
            raise ValueError(f'Pas assez de photos pour {name}.')
        selections.append((name, label, {'train':tr[a.validation_per_class:a.validation_per_class+a.train_per_class],
                           'validation':tr[:a.validation_per_class], 'test':te[:a.test_per_class]}))
    if a.device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA demandé mais indisponible.')
    device = 'cuda' if a.device == 'cuda' or (a.device == 'auto' and torch.cuda.is_available()) else 'cpu'
    print('Calcul sur',device,flush=True)
    base = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1).eval()
    class Extractor(nn.Module):
        def __init__(self, backbone):
            super().__init__(); self.features=backbone.features
        def forward(self, image):
            return self.features(image).mean(dim=(2,3))
    model = Extractor(base).eval()
    a.out.mkdir(parents=True,exist_ok=True)
    # Manifest publié en dernier : un calcul interrompu ne doit pas être chargé comme pack valide.
    manifest_path = a.out/'manifest.json'
    manifest_path.unlink(missing_ok=True)
    onnx_path = a.out/'extractor.onnx'
    dummy = torch.zeros(1,3,224,224)
    torch.onnx.export(model,dummy,str(onnx_path),input_names=['image'],output_names=['embedding'],
                      opset_version=17,dynamo=False)
    onnx.checker.check_model(str(onnx_path))
    # Vérification que le fichier déployé produit les mêmes caractéristiques que PyTorch.
    ort_session = ort.InferenceSession(str(onnx_path),providers=['CPUExecutionProvider'])
    probe = torch.rand(1,3,224,224, generator=torch.Generator().manual_seed(a.seed))
    with torch.inference_mode(): ref = model(probe).numpy()
    actual = ort_session.run(['embedding'],{'image':probe.numpy()})[0]
    np.testing.assert_allclose(actual,ref,rtol=2e-3,atol=2e-4)
    del ort_session
    model.to(device)
    mean=np.array([.485,.456,.406],dtype=np.float32)
    std=np.array([.229,.224,.225],dtype=np.float32)
    def load_image(path):
        # Redimensionnement direct (sans recadrage), comme dans app.js ; légères différences
        # possibles entre l'interpolation du navigateur et celle de Pillow.
        with Image.open(path) as im:
            im=ImageOps.exif_transpose(im).convert('RGB').resize((224,224),Image.Resampling.BILINEAR)
            arr=np.asarray(im,dtype=np.float32)/255.0
        return ((arr-mean)/std).transpose(2,0,1)
    manifest={'format':'melh-int8-v1','title':'Intel Image Classification – photos de paysages',
              'source':f'https://www.kaggle.com/datasets/{HANDLE}', 'seed':a.seed,'dimension':1280,
              'extractor':{'type':'mobilenet_v2_torchvision_v1','file':'extractor.onnx',
                           'input':[1,3,224,224],'resize':'stretch-bilinear','mean':mean.tolist(),'std':std.tolist()},
              'quantization':'int8 per row, renormalized L2 during training','classes':[]}
    offset=0
    temp=a.out/'features.tmp'
    with temp.open('wb') as out, torch.inference_mode():
        for name,label,splits in selections:
            entry={'name':label,'source_class':name}
            for split,paths in splits.items():
                count=0
                for i in range(0,len(paths),a.batch_size):
                    # En cas d'image illisible, arrêt explicite plutôt que de modifier les splits silencieusement.
                    batch=np.stack([load_image(path) for path in paths[i:i+a.batch_size]])
                    values=model(torch.from_numpy(batch).to(device)).cpu().numpy()
                    if values.shape[1]!=1280 or not np.isfinite(values).all():
                        raise ValueError('Vecteurs inattendus ou non finis.')
                    # Mise à l'échelle par vecteur. La normalisation L2 au chargement annule le facteur.
                    scale=np.maximum(np.max(np.abs(values),axis=1,keepdims=True),1e-12)/127
                    q=np.clip(np.rint(values/scale),-127,127).astype(np.int8)
                    out.write(q.tobytes()); count+=len(q)
                    if count%512<a.batch_size or count==len(paths):
                        print(f'{label} / {split}: {count}/{len(paths)}',flush=True)
                entry[split]={'offset':offset,'count':count};offset+=count
            manifest['classes'].append(entry)
    temp.replace(a.out/'features.bin')
    assert (a.out/'features.bin').stat().st_size==offset*1280
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    (a.out/'SOURCE.txt').write_text('Source : Intel Image Classification / Puneet Bansal / Intel / Analytics Vidhya\n'+manifest['source']+'\nAucune photographie originale dans ce pack. Vérifier les droits de diffusion des données dérivées et des poids avant hébergement public.\n',encoding='utf-8')
    archive=shutil.make_archive(str(a.out.resolve()),'zip',root_dir=a.out)
    print('Pack créé :',archive,'; exemples :',offset,'; taille vecteurs :',round(offset*1280/1e6,2),'Mo',flush=True)

if __name__=='__main__':
    main()
