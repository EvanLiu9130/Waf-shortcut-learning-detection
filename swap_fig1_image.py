# -*- coding: utf-8 -*-
"""
把 Fig.1（Direction A F1 Macro vs Attack F1）換成含 Attack FNR 的新版
outputs/fixed_v2/attack_f1_A_vs_macro.png，並調整 drawing 的 extent
以符合新圖片的長寬比（避免被拉伸變形）。

直接在 docx 的 zip 內把 word/media/image1.jpg 換成新圖（轉成 JPEG 以維持
原本宣告的 content-type），並同步修正 word/document.xml 內 wp:extent /
a:ext 的 cy，使其與新圖片的實際長寬比一致（cx 維持不變）。
"""
import re
import shutil
import zipfile
from pathlib import Path
from io import BytesIO

from PIL import Image

DOCX = "Adversarial_Robustness_and_Zero_day_Attack_Detection_in_Web_Applications_using_Deep_Learning_Models(newest).docx"
NEW_PNG = "outputs/fixed_v2/attack_f1_A_vs_macro.png"
MEDIA_NAME = "word/media/image1.jpg"

ORIG_CX = 3029115  # EMU, 維持不變


def _patch_extent_for_rid(text, rid, new_cy):
    """只修改緊鄰指定 r:embed rid 的那個 drawing block 內的 wp:extent / a:ext，
    避免誤改到其他張圖片（有些圖片剛好共用相同的原始尺寸）。

    OOXML 結構裡 wp:extent 在 r:embed 之前（wp:inline 開頭），
    a:ext 則在 r:embed 之後（pic:spPr/a:xfrm 內），所以要分別往前/往後找。
    """
    rid_pat = re.compile(rf'r:embed="{rid}"')
    m = rid_pat.search(text)
    if not m:
        raise RuntimeError(f"找不到 r:embed=\"{rid}\"")

    before = text[max(0, m.start() - 2000):m.start()]
    after = text[m.end():m.end() + 2000]

    wp_pat = re.compile(r'<wp:extent cx="(\d+)" cy="(\d+)"')
    a_pat = re.compile(r'<a:ext cx="(\d+)" cy="(\d+)"')
    wp_matches = list(wp_pat.finditer(before))
    a_matches = list(a_pat.finditer(after))
    if not wp_matches:
        raise RuntimeError(f"在 {rid} 之前找不到 wp:extent")
    if not a_matches:
        raise RuntimeError(f"在 {rid} 之後找不到 a:ext")

    wp_m = wp_matches[-1]
    a_m = a_matches[0]
    cx = wp_m.group(1)
    assert a_m.group(1) == cx, "wp:extent 與 a:ext 的 cx 不一致，需人工檢查"

    before_start = max(0, m.start() - 2000)
    new_before = before[:wp_m.start()] + f'<wp:extent cx="{cx}" cy="{new_cy}"' + before[wp_m.end():]
    new_after = after[:a_m.start()] + f'<a:ext cx="{cx}" cy="{new_cy}"' + after[a_m.end():]

    print(f"Patched extent near {rid}: cx={cx} cy={new_cy}")
    return (
        text[:before_start] + new_before
        + text[m.start():m.end()]
        + new_after + text[m.end() + 2000:]
    )


def main():
    img = Image.open(NEW_PNG).convert("RGB")
    w, h = img.size
    new_cy = round(ORIG_CX * h / w)

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    new_bytes = buf.getvalue()

    tmp_path = DOCX + ".tmp"
    with zipfile.ZipFile(DOCX, "r") as zin, zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename == MEDIA_NAME:
                data = new_bytes
            elif item.filename == "word/document.xml":
                text = data.decode("utf-8")
                data = _patch_extent_for_rid(text, "rId5", new_cy).encode("utf-8")
            zout.writestr(item, data)

    shutil.move(tmp_path, DOCX)
    print(f"Swapped {MEDIA_NAME} -> {NEW_PNG} ({w}x{h}), saved to {DOCX}")


if __name__ == "__main__":
    main()
