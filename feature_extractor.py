from typing import Literal
import numpy as np
from PIL import Image
import torch
import torchvision.models as models
import torchvision.transforms as T

ExtractorName = Literal[
    "Extractor 1",
    "Extractor 2",
    "Extractor 3",
    "Extractor 4",
    "Extractor 5",
]


class BaseExtractor:
    def __call__(self, img: Image.Image) -> np.ndarray:
        raise NotImplementedError


class RGBSpatialHistExtractor1(BaseExtractor):
    """
    Extractor 1 Mejorado:
    Histograma RGB con información espacial más fina y luminancia.
    - Imagen en RGB, redimensionada a 256x256.
    - Se divide en una rejilla 4x4 (16 celdas).
    - Para cada celda: histograma RGB (8x8x8 bins) + histograma de luminancia (Y).
    - Vector final: 16 * (512 + 16) ≈ 8.4k dimensiones.
    - Más detallado y robusto frente a cambios de iluminación.
    """

    def __init__(self, num_bins_rgb: int = 8, num_bins_y: int = 16, grid_size: int = 4):
        self.num_bins_rgb = num_bins_rgb
        self.num_bins_y = num_bins_y
        self.grid_size = grid_size

    def __call__(self, img: Image.Image) -> np.ndarray:
        import cv2
        img = img.convert("RGB").resize((256, 256))
        arr = np.asarray(img, dtype=np.uint8)
        h, w, _ = arr.shape
        gh = h // self.grid_size
        gw = w // self.grid_size

        feats = []
        for gy in range(self.grid_size):
            for gx in range(self.grid_size):
                patch = arr[gy*gh:(gy+1)*gh, gx*gw:(gx+1)*gw, :]

                # Histograma RGB (3D)
                hist_rgb = cv2.calcHist(
                    [patch], [0, 1, 2], None,
                    [self.num_bins_rgb]*3,
                    [0, 256, 0, 256, 0, 256]
                )
                hist_rgb = cv2.normalize(hist_rgb, hist_rgb).flatten()

                # Luminancia Y
                y_channel = cv2.cvtColor(patch, cv2.COLOR_RGB2YCrCb)[:, :, 0]
                hist_y = cv2.calcHist(
                    [y_channel], [0], None, [self.num_bins_y], [0, 256]
                )
                hist_y = cv2.normalize(hist_y, hist_y).flatten()

                feats.append(hist_rgb)
                feats.append(hist_y)

        feat = np.concatenate(feats, axis=0)
        feat = feat / (np.linalg.norm(feat) + 1e-8)
        return feat[np.newaxis, :].astype("float32")



class HSVSpatialHistExtractor2(BaseExtractor):
    """
    Extractor 2:
    Histograma de color en HSV con información espacial.
    - Igual que el 1, pero en espacio HSV.
    - 2x2 celdas, 3 canales (H,S,V), 16 bins por canal.
    - Vector final: 192 dimensiones.
    """

    def __init__(self, num_bins: int = 16, grid_size: int = 2):
        self.num_bins = num_bins
        self.grid_size = grid_size

    def __call__(self, img: Image.Image) -> np.ndarray:
        img = img.convert("HSV").resize((256, 256))
        arr = np.asarray(img, dtype=np.float32)
        h, w, _ = arr.shape
        gh = h // self.grid_size
        gw = w // self.grid_size

        feats = []
        for gy in range(self.grid_size):
            for gx in range(self.grid_size):
                patch = arr[gy*gh:(gy+1)*gh, gx*gw:(gx+1)*gw, :]
                for c in range(3):
                    channel = patch[:, :, c].ravel()
                    hist, _ = np.histogram(
                        channel,
                        bins=self.num_bins,
                        range=(0.0, 255.0),
                        density=False,
                    )
                    feats.append(hist.astype(np.float32))

        feat = np.concatenate(feats, axis=0)
        norm = np.linalg.norm(feat) + 1e-8
        feat = feat / norm
        return feat[np.newaxis, :].astype("float32")


class LBPTextureExtractor3(BaseExtractor):
    """
    Extractor 3: Local Binary Patterns (LBP)
    Descriptor de textura que captura patrones locales en la imagen.
    - Convierte a escala de grises 256x256
    - Divide en rejilla 4x4 (16 celdas)
    - Calcula LBP en cada celda (8 vecinos)
    - Histograma de 256 bins por celda
    - Vector final: 16 celdas * 256 bins = 4096 dimensiones
    
    Captura patrones de textura (pelaje, plumas, piel) clave para animales.
    """

    def __init__(self, grid_size=4, n_bins=256):
        self.grid_size = grid_size
        self.n_bins = n_bins

    def compute_lbp_pixel(self, img, x, y):
        """Calcula LBP de un pixel comparando con 8 vecinos"""
        center = img[x, y]
        code = 0
        
        # 8 vecinos en sentido horario desde arriba-izquierda
        neighbors = [
            (-1, -1), (-1, 0), (-1, 1),
            (0, 1), (1, 1), (1, 0),
            (1, -1), (0, -1)
        ]
        
        for i, (dx, dy) in enumerate(neighbors):
            nx, ny = x + dx, y + dy
            if 0 <= nx < img.shape[0] and 0 <= ny < img.shape[1]:
                if img[nx, ny] >= center:
                    code |= (1 << i)
        
        return code

    def __call__(self, img: Image.Image) -> np.ndarray:
        # Convertir a escala de grises
        img_gray = img.convert("L").resize((256, 256))
        arr = np.asarray(img_gray, dtype=np.uint8)
        
        h, w = arr.shape
        gh = h // self.grid_size
        gw = w // self.grid_size
        
        feats = []
        
        # Calcular LBP por celdas
        for gy in range(self.grid_size):
            for gx in range(self.grid_size):
                # Extraer celda
                y_start = gy * gh
                y_end = (gy + 1) * gh
                x_start = gx * gw
                x_end = (gx + 1) * gw
                
                cell = arr[y_start:y_end, x_start:x_end]
                
                # Calcular LBP de la celda (evitar bordes)
                lbp_codes = []
                for i in range(1, cell.shape[0] - 1):
                    for j in range(1, cell.shape[1] - 1):
                        # Usar coordenadas relativas a la celda
                        code = self.compute_lbp_pixel(cell, i, j)
                        lbp_codes.append(code)
                
                # Histograma de LBP
                if len(lbp_codes) > 0:
                    hist, _ = np.histogram(lbp_codes, bins=self.n_bins, range=(0, 255))
                    feats.append(hist.astype(np.float32))
                else:
                    # Si la celda es muy pequeña, vector de ceros
                    feats.append(np.zeros(self.n_bins, dtype=np.float32))
        
        # Concatenar histogramas de todas las celdas
        feat = np.concatenate(feats, axis=0)
        
        # Normalizar L2
        norm = np.linalg.norm(feat) + 1e-8
        feat = feat / norm
        
        return feat[np.newaxis, :].astype("float32")


# Modelos CNN globales
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

_resnet18 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
_resnet18.fc = torch.nn.Identity()
_resnet18.eval()
_resnet18.to(_device)

_mobilenet = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
_mobilenet.classifier = torch.nn.Identity()
_mobilenet.eval()
_mobilenet.to(_device)

_cnn_transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])


class CNNResNetExtractor4(BaseExtractor):
    """
    Extractor 4:
    Características profundas con ResNet18 preentrenada (ImageNet).
    - Salida: vector de 512 dimensiones.
    """

    def __call__(self, img: Image.Image) -> np.ndarray:
        img = img.convert("RGB")
        x = _cnn_transform(img).unsqueeze(0).to(_device)
        with torch.no_grad():
            feat = _resnet18(x)
        feat = feat.cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(feat) + 1e-8
        feat = feat / norm
        return feat


class CNNMobileNetExtractor5(BaseExtractor):
    """
    Extractor 5:
    Características profundas con MobileNetV3 Small preentrenada (ImageNet).
    - Salida: vector de 576 dimensiones.
    """

    def __call__(self, img: Image.Image) -> np.ndarray:
        img = img.convert("RGB")
        x = _cnn_transform(img).unsqueeze(0).to(_device)
        with torch.no_grad():
            feat = _mobilenet(x)
        feat = feat.cpu().numpy().astype(np.float32)
        norm = np.linalg.norm(feat) + 1e-8
        feat = feat / norm
        return feat


def get_feature_extractor(name: ExtractorName) -> BaseExtractor:
    if name == "Extractor 1":
        return RGBSpatialHistExtractor1()
    elif name == "Extractor 2":
        return HSVSpatialHistExtractor2()
    elif name == "Extractor 3":
        return LBPTextureExtractor3() 
    elif name == "Extractor 4":
        return CNNResNetExtractor4()
    elif name == "Extractor 5":
        return CNNMobileNetExtractor5()
    else:
        raise ValueError(f"Extractor desconocido: {name}")
