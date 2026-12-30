"""读图、生成模型输入，以及人工审核时的图像预览。"""

import base64
import mimetypes
from io import BytesIO
from math import ceil
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps
from pillow_heif import register_heif_opener

register_heif_opener()
# 扩展名负责筛选，真正解码时仍检查文件内容。前端也使用这份清单。
FORMATS = {
    "JPEG": (".jpg", ".jpeg"), "PNG": (".png",), "HEIF": (".heic", ".heif"),
    "WEBP": (".webp",), "AVIF": (".avif",), "BMP": (".bmp",), "TIFF": (".tif", ".tiff"),
}
SUPPORTED_EXTENSIONS = {ext for group in FORMATS.values() for ext in group}


def list_images(directory, skipped=None):
    """只遍历指定目录，保留文件名和扩展名原本的大小写。"""
    folder = Path(directory)
    if not folder.is_dir():
        raise ValueError(f"找不到图片目录 {folder}")
    files = []
    for path in sorted(folder.iterdir()):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext in SUPPORTED_EXTENSIONS:
            files.append(path)
        elif skipped is not None:
            # 只报告可辨认的图片后缀，避免把目录中的答案表也算作图片。
            mime = mimetypes.guess_type(path.name)[0] or ""
            if mime.startswith("image/") or ext in {".dng", ".raw", ".cr3", ".cr2", ".nef", ".arw"}:
                skipped.append(path.name)
    return files


def load_image(source, notices=None):
    """从路径或上传的字节读取图片，按实际编码解码。"""
    if isinstance(source, bytes):
        source = BytesIO(source)
    try:
        with Image.open(source, formats=list(FORMATS)) as original:
            # HEIF 插件默认选主图，其他多帧格式取第一页或首帧。
            count = getattr(original, "n_frames", 1)
            if count > 1 and notices is not None:
                selected = "主图" if original.format == "HEIF" else "首帧或第一页"
                notices.append(f"共 {count} 帧或页，仅处理{selected}，请另行核查其余内容")
            image = ImageOps.exif_transpose(original)
            # 新画布只复制像素，避免 GPS、地名描述等元数据泄漏给模型。
            clean = Image.new("RGB", image.size, "white")
            if "A" in image.getbands() or "transparency" in image.info:
                rgba = image.convert("RGBA")
                clean.paste(rgba, mask=rgba.getchannel("A"))
            else:
                clean.paste(image.convert("RGB"))
            return clean
    except (OSError, ValueError, SyntaxError, EOFError, Image.DecompressionBombError) as exc:
        raise ValueError("图片损坏、过大或当前解码器不支持其实际格式") from exc


def prepare_image(image):
    """限制长边，保留宽高比，不放大小图。"""
    result = image.copy()
    result.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    return result


def encode_image(image):
    """把处理好的全图编码为模型可接收的 JPEG 数据。"""
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def enhance(image, settings):
    """每次都从干净原图开始处理，防止滑块调整时效果不断累积。"""
    result = image.copy()
    for key, operation in [
        ("brightness", ImageEnhance.Brightness),
        ("contrast", ImageEnhance.Contrast),
        ("sharpness", ImageEnhance.Sharpness),
    ]:
        factor = settings.get(key, 1.0)
        if factor != 1.0:
            result = operation(result).enhance(factor)
    return result


def _pixel_box(image, bbox):
    """将 0–1000 坐标转为 Pillow 裁剪区域，右边和下边不包含在内。"""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    if not all(type(v) in (int, float) for v in bbox):
        return None
    left, top, right, bottom = bbox
    if not (0 <= left < right <= 1000 and 0 <= top < bottom <= 1000):
        return None
    w, h = image.size
    return (int(left * w / 1000), int(top * h / 1000),
            ceil(right * w / 1000), ceil(bottom * h / 1000))


def draw_boxes(image, evidence, selected=None):
    """只在预览副本上画框，防止二次推理读到界面标记。"""
    preview = image.copy()
    draw = ImageDraw.Draw(preview)
    line = max(2, max(image.size) // 400)
    font = ImageFont.load_default(size=max(14, line * 6))
    for item in evidence:
        box = _pixel_box(image, item.get("bbox"))
        if box is None:
            continue
        left, top, right, bottom = box
        active = item["id"] == selected
        color = "#ffb735" if active else "#46e2db"
        draw.rectangle((left, top, right - 1, bottom - 1),
                       outline=color, width=line * 2 if active else line)
        text = str(item["id"])
        x = min(left, max(0, image.width - font.size * len(text) - 4))
        y = max(0, top - font.size - 5)
        draw.text((x + 2, y), text, fill=color, font=font, stroke_width=2, stroke_fill="black")
    return preview


def crop_box(image, bbox, *, padding=0.15):
    """人工预览默认外扩 15%，模型核查框内事实时用 padding=0。"""
    box = _pixel_box(image, bbox)
    if box is None:
        raise ValueError("证据框坐标无效")
    left, top, right, bottom = box
    dx, dy = round((right - left) * padding), round((bottom - top) * padding)
    return image.crop((max(0, left - dx), max(0, top - dy),
                       min(image.width, right + dx), min(image.height, bottom + dy)))


def preview_batch(folder):
    """离线跑完目录中的图片，用第一张成功的图片展示处理效果。"""
    files = list_images(folder)
    settings = {"brightness": 1.3, "contrast": 1.2, "sharpness": 1.5}
    # 固定框只验证坐标转换和裁剪，不代表模型识别到的证据。
    box = [200, 100, 700, 500]
    evidence = [{"id": 1, "bbox": box}]
    preview = None
    passed = 0
    for path in files:
        try:
            original = load_image(path)
            prepared = prepare_image(original)
            # 解码实际待发送的 JPEG，检查尺寸和 EXIF。这里没有网络请求。
            encoded = encode_image(prepared)
            data = base64.b64decode(encoded.split(",", 1)[1], validate=True)
            with Image.open(BytesIO(data)) as jpeg:
                if jpeg.size != prepared.size or max(jpeg.size) > 2048 or jpeg.getexif():
                    raise ValueError("请检查送模尺寸或 EXIF 清理")
                model_input = jpeg.copy()
            enhanced = enhance(original, settings)
            marked = draw_boxes(original, evidence, selected=1)
            crop = crop_box(original, box)
            print(f"{path.name}  原图 {original.size} → 送模 {model_input.size}  局部 {crop.size}")
            passed += 1
            if preview is None:
                preview = (path.name, model_input, enhanced, marked, crop)
        except (OSError, ValueError) as error:
            print(f"{path.name}  失败：{error}")

    print(f"处理成功 {passed}/{len(files)} 张，未调用 API。")
    if preview is None:
        raise SystemExit("没有可预览的图片，请检查输入目录。")

    # 将四个视图拼在一起，避免一次打开几十个窗口。
    name, *views = preview
    sheet = Image.new("RGB", (1600, 1100), "#102735")
    draw = ImageDraw.Draw(sheet)
    titles = ["1   Model input (JPEG)", "2   Enhanced", "3   Test box (manual)", "4   Crop (+15%)"]
    for i, view in enumerate(views):
        x, y = (i % 2) * 800, (i // 2) * 550
        draw.text((x + 20, y + 12), titles[i], fill="white", font=ImageFont.load_default(size=23))
        tile = ImageOps.contain(view, (770, 490))
        sheet.paste(tile, (x + (800 - tile.width) // 2, y + 50 + (490 - tile.height) // 2))
    output = Path(__file__).resolve().parents[2] / "runs" / "image_preview.jpg"
    output.parent.mkdir(exist_ok=True)
    sheet.save(output, quality=94)
    print(f"对照图取自 {name}，已保存至 {output}")
    return sheet


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[2] / "data" / "images"
    preview_batch(folder).show()
