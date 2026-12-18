from PIL import Image, ImageDraw
from writernet.document import segment_lines


def test_three_separated_text_rows():
    image = Image.new('RGB', (650, 251), 'white')
    draw = ImageDraw.Draw(image)
    for y in (25, 90, 150):
        for x in range(15, 600, 24):
            draw.line([(x, y), (x + 12, y + 5), (x + 17, y - 3)], fill='black', width=3)
    regions = segment_lines(image)
    assert len(regions) == 3
    assert all(regions[i].box[1] <= regions[i+1].box[1] for i in range(2))
