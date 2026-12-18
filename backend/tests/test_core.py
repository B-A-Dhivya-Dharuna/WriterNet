import numpy as np
from PIL import Image
from writernet.core import PadLine, cluster_embeddings, WriterNetService

def test_pad_line_dimensions():
    image = Image.new('RGB', (1000, 80), 'white')
    assert PadLine()(image).size == (512, 128)

def test_cluster_single():
    assert cluster_embeddings(np.ones((1, 128)))[0] == 0

def test_cluster_two_identical_vectors():
    v = np.zeros((2, 128), dtype=np.float32)
    v[:, 0] = 1
    assert len(set(cluster_embeddings(v))) == 1

def test_checkpoint_load_and_embedding():
    from pathlib import Path
    checkpoint = Path(__file__).resolve().parents[1] / 'models' / 'writernet_v1_1.pth'
    service = WriterNetService(checkpoint, device='cpu')
    embedding = service.embed(Image.new('RGB', (512, 128), 'white'))
    assert embedding.shape == (128,)
    assert np.isfinite(embedding).all()
    assert np.isclose(np.linalg.norm(embedding), 1, atol=1e-5)
