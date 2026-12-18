"""WriterNet 1.1 inference on cropped handwritten LINE images."""
from pathlib import Path
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision import models, transforms
from PIL import Image
from sklearn.metrics.pairwise import cosine_distances
from sklearn.cluster import AgglomerativeClustering

PAIR_THRESHOLD = 0.10666666666666666
CLUSTER_THRESHOLD = 0.15

class WriterNet(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet18(weights=None)
        backbone.fc = nn.Identity()
        self.encoder = backbone
        self.embedding = nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 128))

    def encode(self, x):
        return F.normalize(self.embedding(self.encoder(x)), p=2, dim=1)

    def forward(self, x):
        return self.encode(x)

class PadLine:
    def __init__(self, size=(128, 512)):
        self.height, self.width = size

    def __call__(self, img):
        img = img.convert('RGB')
        scale = min(self.width / img.width, self.height / img.height)
        w = max(1, round(img.width * scale))
        h = max(1, round(img.height * scale))
        img = img.resize((w, h), Image.Resampling.BILINEAR)
        canvas = Image.new('RGB', (self.width, self.height), (255, 255, 255))
        canvas.paste(img, ((self.width-w)//2, (self.height-h)//2))
        return canvas

TRANSFORM = transforms.Compose([
    PadLine(), transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

@dataclass
class Verification:
    decision: str
    cosine_distance: float
    cosine_similarity: float
    threshold: float

class WriterNetService:
    def __init__(self, checkpoint, device=None):
        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        checkpoint = Path(checkpoint)
        if not checkpoint.is_file():
            raise FileNotFoundError(f'Checkpoint missing: {checkpoint}')
        payload = torch.load(checkpoint, map_location='cpu', weights_only=True)
        state = payload.get('model_state_dict', payload)
        self.model = WriterNet().to(self.device)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()

    @torch.inference_mode()
    def embed(self, image):
        """image: PIL image or local path. Returns unit-length 128-D vector."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                tensor = TRANSFORM(img).unsqueeze(0)
        else:
            tensor = TRANSFORM(image).unsqueeze(0)
        vector = self.model.encode(tensor.to(self.device)).cpu().numpy()[0]
        return vector

    @torch.inference_mode()
    def embed_many(self, images, batch_size=16):
        if not images:
            raise ValueError('Provide at least one handwriting image.')
        vectors = []
        for start in range(0, len(images), batch_size):
            batch = []
            for image in images[start:start+batch_size]:
                if isinstance(image, (str, Path)):
                    with Image.open(image) as img:
                        batch.append(TRANSFORM(img))
                else:
                    batch.append(TRANSFORM(image))
            x = torch.stack(batch).to(self.device)
            vectors.append(self.model.encode(x).cpu().numpy())
        return np.concatenate(vectors, axis=0)

    def verify(self, first, second, threshold=PAIR_THRESHOLD):
        vectors = self.embed_many([first, second])
        similarity = float(np.clip(np.dot(vectors[0], vectors[1]), -1, 1))
        distance = 1 - similarity
        return Verification('Same writer' if distance <= threshold else 'Different writers',
                            distance, similarity, threshold)

    def cluster(self, images, threshold=CLUSTER_THRESHOLD):
        vectors = self.embed_many(images)
        return cluster_embeddings(vectors, threshold), vectors

def cluster_embeddings(vectors, threshold=CLUSTER_THRESHOLD):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != 128 or len(vectors) == 0:
        raise ValueError('Expected a nonempty (N, 128) embedding matrix.')
    if not 0 < threshold <= 2:
        raise ValueError('Cosine distance threshold must be in (0, 2].')
    if len(vectors) == 1:
        return np.array([0], dtype=int)
    distances = cosine_distances(vectors)
    return AgglomerativeClustering(n_clusters=None, distance_threshold=threshold,
                                    metric='precomputed', linkage='average').fit_predict(distances)
