# NightVision Gen : notes des orateurs (10 slides, 10 à 12 min)

## 1. NightVision Gen

Mouaad (30 s). Bonjour, voici NightVision Gen, la fiche 10 : éclaircir des photos de nuit avec un modèle de diffusion que nous avons entraîné nous-mêmes, depuis zéro, guidé par une carte d'illumination. Plan : problématique, modèle, résultats.

## 2. Rendre visible ce qui est dans le noir, sans abîmer les objets utiles

Mouaad (1 min). Trois difficultés : sombre, bruitée, couleurs faussées. Applications : vidéosurveillance, conduite, téléphones. Deux questions différentes : la fidélité, mesurée sur LOL-v2 où l'on a la vraie photo ; l'utilité pour un détecteur, mesurée sur ExDark. Ces deux questions n'auront pas la même réponse : c'est le fil rouge.

## 3. Deux jeux de données, un découpage sans fuite

Mouaad (1 min 15). LOL-v2 donne des paires alignées. ExDark donne de vraies scènes de nuit avec des objets annotés, uniquement pour l'évaluation. Manipulation importante : un tirage au hasard mettait 26 scènes quasi identiques des deux côtés. Nous regroupons les images en scènes et tirons des scènes entières. Validation prise dans le train, test utilisé une seule fois à la fin. Je passe la parole à Steven.

## 4. Diffusion conditionnelle + guide Retinex

Steven (1 min 15). Le modèle de diffusion apprend le chemin inverse d'un bruitage : il prédit le bruit ajouté. Pour générer, on part du bruit et on nettoie en 50 pas, en lui montrant la photo sombre. Retinex : image = réflectance × illumination. Nous estimons la lumière sans apprentissage par le maximum des couleurs lissé. Cette carte est seulement un guide.

## 5. Le pipeline, de l'entrée à la sortie

Steven (1 min 30). Entrées : la photo sombre, la carte d'illumination (variantes B et C), l'image bruitée et le pas de temps. Elles sont concaténées et passent dans le U-Net de 13,6 millions de paramètres, qui prédit le bruit. À l'entraînement on ajoute deux pertes : les contours (Sobel) pour la variante C, et l'exposition par blocs, ajoutée après avoir constaté une surexposition d'environ 20 %. À l'inférence, 50 pas DDIM donnent l'image restaurée, ensuite passée au détecteur gelé. L'ablation A, B, C ajoute un ingrédient à la fois.

## 6. Environnement et choix des paramètres

Steven (1 min). Tout a tourné sur un PC portable avec une RTX 3070 de 8 Go, sous Windows. Patchs de 128 pixels, lots de 16, AdamW, 20 000 à 30 000 pas, environ 2 h 30 par modèle. Chaque choix a été fait sur la validation. Nous avons aussi gardé les essais qui n'ont pas marché. Soufiane présente les résultats.

## 7. Mieux que les méthodes classiques en SSIM et LPIPS

Soufiane (1 min 30). Sur les 100 images de test, mesurées une seule fois : nos modèles battent gamma et CLAHE en SSIM et en LPIPS. Gamma garde le meilleur PSNR, mais l'écart n'est pas significatif : nous l'avons vérifié par bootstrap sur les 43 scènes. La perte d'exposition apporte environ +1 dB. B sans exposition est bruité : son checkpoint avait été choisi sur le seul PSNR, une erreur de protocole que nous signalons.

## 8. Mais la restauration n'aide pas le détecteur

Soufiane (1 min). Deuxième question : nos images aident-elles un détecteur ? Non. Le détecteur trouve déjà bien les objets sur les photos sombres : 0,627. Nos modèles font baisser la mAP. Mais l'ablation reste lisible : A < B < C. Hamza explique pourquoi.

## 9. Pourquoi l'œil et la machine ne sont pas d'accord

Hamza (1 min 30). La cause principale est le décalage de domaine : appris sur des intérieurs, appliqué à des rues. Le modèle fait dériver les couleurs, invente des textures dans les grandes zones noires, et efface les petits objets. Limites : le temps de calcul, le peu de données, la réduction à 768 pixels. Pistes : doser la correction, donner une vue globale de l'image, entraîner sur de vraies scènes de nuit. Notre encadrante nous a demandé des expériences supplémentaires : restauration résiduelle, nouvelles comparaisons, patchs plus grands. Nous n'avons pas pu les faire dans le temps imparti : elles représentent environ 65 à 70 heures de calcul sur notre seul portable. Nous avons aussi repéré un défaut à corriger en premier : sur ExDark, notre modèle travaille sur des images réduites à 768 pixels, alors que gamma et CLAHE gardent la taille d'origine. Une partie de l'écart de mAP peut venir de là.

## 10. Une meilleure image pour l'œil n'est pas une image plus utile pour la machine.

Hamza (1 min). Un modèle de diffusion entraîné depuis zéro sur 619 paires restaure bien la structure, mieux que les méthodes classiques. Mais une meilleure image pour l'œil n'est pas une image plus utile pour un détecteur. Tout est reproductible : code, notebook, images générées et article. Merci, nous répondons à vos questions.
