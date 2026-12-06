# Laboratoire IA — classification de photographies

Application statique en français, conçue pour GitHub Pages et un lien Moodle. Aucun serveur d'entraînement, aucun compte Kaggle pour les élèves, aucune clé API dans le navigateur. Les poids du classificateur softmax sont réellement entraînés par descente de gradient en mini-lots (Web Worker). MobileNetV2 est gelé : seuls les poids du classificateur final changent.

## 1. Tester immédiatement l'interface

Décompresser l'archive. Dans le dossier qui contient `index.html`, lancer `python -m http.server 8000` (ou `py -m http.server 8000` sous Windows), puis ouvrir `http://localhost:8000`. Ne pas ouvrir index.html par double-clic : un Web Worker peut être bloqué par `file://`.

Cliquer sur **Démo sur données artificielles**. Celle-ci entraîne réellement un classificateur sur des vecteurs synthétiques déterministes, mais ne permet pas de reconnaître des photos et ses mesures ne sont pas représentatives du dataset Intel.

## 2. Préparer les vraies données (une seule fois)

Source : https://www.kaggle.com/datasets/puneet6060/intel-image-classification

### Option A — directement sur Kaggle (recommandée)

1. Ouvrir https://www.kaggle.com/code et créer un notebook. Importer `preparation/preparer_sur_kaggle.ipynb` via l'option d'importation de notebook (ou ouvrir le fichier avec Jupyter et copier ses cellules).
2. Ajouter le dataset **Intel Image Classification**, publié par `puneet6060`, via Add Input / Add Data. Activer Internet pour les poids MobileNetV2 et les dépendances ; si possible sélectionner un GPU. Les fonctionnalités et quotas Kaggle dépendent du compte.
3. Exécuter les cellules. Le notebook cherche les dossiers `seg_train` et `seg_test` sous `/kaggle/input`, et crée `/kaggle/working/pack-intel.zip`. Aucun token Kaggle à saisir dans ce notebook quand le dataset est attaché.
4. Récupérer `pack-intel.zip` dans les fichiers du notebook (éventuellement après enregistrement de la version), puis décompresser.

### Option B — sur votre PC Windows, sans GPU NVIDIA

Python 3.11 ou 3.12 recommandé. Dans PowerShell, à la racine du dossier :

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r preparation\requirements.txt
```

Pour le téléchargement automatique, créer un jeton sur https://www.kaggle.com/settings (section API / API Tokens). Configurer le jeton avec le mécanisme officiel KaggleHub, par exemple depuis Python interactif :

```powershell
.\.venv\Scripts\python.exe -c "import kagglehub; kagglehub.login()"
.\.venv\Scripts\python.exe preparation\prepare.py --device cpu --out pack-intel
```

Autre possibilité : télécharger le ZIP Intel depuis Kaggle manuellement, le décompresser, puis indiquer le chemin :

```powershell
.\.venv\Scripts\python.exe preparation\prepare.py --dataset "C:\Datasets\Intel" --device cpu --out pack-intel
```

Le calcul initial peut être long sur CPU. Pour un essai réduit : ajouter `--train-per-class 100 --validation-per-class 20 --test-per-class 20`. Pour l'ensemble normal, les valeurs par défaut gardent jusqu'à 2 000 images d'entraînement par catégorie et 100 de validation et de test par catégorie. Les images du test officiel sont distinctes de celles de l'entraînement selon la répartition fournie ; le script ne vérifie pas les doublons visuels ou les fuites du préentraînement ImageNet.

## 3. Déployer sur GitHub Pages

- Créer un dépôt, par exemple `laboratoire-entrainement-ia`.
- Ajouter `index.html`, `style.css`, `app.js`, `core.js`, `worker.js` et le dossier `data` (avec `.gitkeep` si vide). Le dossier `preparation` et ce README sont facultatifs pour le site.
- Settings → Pages → Build and deployment → Deploy from a branch → `main` / `(root)` → Save. Pas besoin de GitHub Actions.
- Dans Moodle, ajouter une ressource URL pointant vers le site GitHub Pages. En cas d'intégration iframe, vérifier les restrictions de téléchargement du navigateur.

**Important :** le dataset Intel porte une mention de droits des auteurs d'origine, sans autorisation claire de redistribution publique. Ne pas publier les images ni le pack dérivé ou les poids si vous n'avez pas vérifié les droits applicables. L'application accepte un chargement local : distribuer les fichiers uniquement selon les droits/conditions applicables à votre usage, puis les sélectionner ensemble. La clé Kaggle ne doit jamais être dans GitHub, dans Moodle ou dans un fichier JavaScript. Le fichier `.gitignore` exclut par défaut les fichiers préparés et les secrets courants. Si vous obtenez les autorisations de diffusion publique, placez les trois fichiers dans `data/`, puis ajoutez-les explicitement au dépôt (`git add -f data/manifest.json data/features.bin data/extractor.onnx`) ; le bouton « Charger les données du site » fonctionnera. Ne forcez pas l'ajout sans autorisation.

## 4. Usage pédagogique

- Choisir 100, 500, 1 000, 5 000 ou 10 000 exemples si disponibles. Le nombre choisi concerne l'entraînement uniquement ; validation et test sont fixes.
- Choisir une graine, un taux d'apprentissage et le nombre de cycles. Pour étudier un biais de représentation, choisir une classe minoritaire ; son poids relatif est un objectif, la répartition réelle est affichée et peut être contrainte par les stocks disponibles.
- Comparer les courbes, le taux de réussite sur le test indépendant et la matrice de confusion. Le test ne sert pas à mettre à jour les poids ; pour un protocole rigoureux, éviter de régler les hyperparamètres à partir du test répété.
- Après entraînement, essayer une photo personnelle. Le réseau ONNX est chargé au premier test et les calculs sont effectués dans le navigateur. La bibliothèque ONNX Runtime Web 1.20.1 est téléchargée depuis jsDelivr ; prévoir l'accès à ce domaine et le WebAssembly. Aucune photo n'est envoyée sur internet.
- Exporter les mesures CSV et le classificateur JSON. Ce JSON seul n'est pas un modèle mobile autonome : il contient les poids et biais softmax et nécessite le même extracteur ONNX, les mêmes transformations et une normalisation L2. Aucun export TensorFlow Lite dans cette version.

## 5. Format technique

`features.bin` contient 1 280 octets int8 par image. Quantification par vecteur suivie d'une renormalisation L2 côté navigateur (la mise à l'échelle par ligne s'annule). 10 000 exemples = 12,8 Mo de vecteurs, hors validation/test et extracteur. Avec les paramètres par défaut, le pack contient environ 16 à 17 Mo de vecteurs, plus l'extracteur ONNX (taille à mesurer après génération). Le navigateur charge tout le pack de vecteurs une seule fois par import ; les entraînements suivants réutilisent ces données. La durée réelle est affichée. Le réseau utilise MobileNetV2 ImageNet1K V1 de torchvision, 224×224 pixels, redimensionnement direct, normalisation RGB ImageNet. La préparation vérifie la cohérence numérique de l'export ONNX sur un exemple. Les interpolations Pillow et Canvas peuvent différer légèrement.

Références : https://github.com/Kaggle/kagglehub ; https://docs.pytorch.org/vision/main/models/generated/torchvision.models.mobilenet_v2.html ; https://onnxruntime.ai/docs/get-started/with-javascript/web.html .

État : code livré, données Intel et poids ONNX non inclus ; il faut exécuter la préparation avec accès aux données et aux poids. Aucun résultat de performance Intel n'est fourni à l'avance.
