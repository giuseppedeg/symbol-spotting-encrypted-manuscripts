import os
import shutil
from src.rendering.render import CharacterRenderer

# Ensure you have a font file, e.g., 'arial.ttf' or a historical font
font = "data/fonts/Courgette/Courgette-Regular.ttf"
fonts = [
    "data/fonts/Arabic/aaagoldenlotus_stg1_ver1_regular.ttf",
    "data/fonts/Arabic/arslan_wessam.ttf",
    "data/fonts/Arabic/KFGQPC_uthman_taha_naskh_regular.ttf",
    "data/fonts/Arabic/NotoNaskhArabic-VariableFont_wght.ttf",
    "data/fonts/greek/Nahal Hever Scribe A.ttf",
    "data/fonts/greek/Nahal Hever Scribe B.ttf",
    "data/fonts/greek/Papyrus P66.ttf",
    "data/fonts/greek/Papyrus P75.ttf",
    "data/fonts/greek/Sinaiticus.ttf",
    "data/fonts/latin/carolus.ttf",
    "data/fonts/latin/mr-dafoe.regular.ttf",
    "data/fonts/latin/schulkursiv.regular.ttf",
    "data/fonts/latin/carolus.ttf",
    "data/fonts/latin/mr-dafoe.regular.ttf",
    "data/fonts/latin/schulkursiv.regular.ttf",
    "data/fonts/runic/BabelStoneRunic.ttf",
    "data/fonts/runic/Junicode.ttf",
    "data/fonts/cuneiform/NotoSansCuneiform-Regular.ttf",
    "data/fonts/Zodiac/MF Zodiac.ttf",
    "data/fonts/Zodiac/MF Zodiac.ttf",
    "data/fonts/Zodiac/MF Zodiac.ttf",
    "data/fonts/Zodiac/MF Zodiac.ttf",
    "data/fonts/general/noto/NotoSansSymbols-Regular.ttf",
    "data/fonts/general/noto/NotoSansSymbols2-Regular.ttf",
    "data/fonts/general/gnufree/FreeSerif.ttf",
]
chartable_files = [
    "data/Symbols_tables/arabic.txt",
    "data/Symbols_tables/arabic.txt",
    "data/Symbols_tables/arabic.txt",
    "data/Symbols_tables/arabic.txt",
    "data/Symbols_tables/greek_01.txt",
    "data/Symbols_tables/greek_01.txt",
    "data/Symbols_tables/greek_01.txt",
    "data/Symbols_tables/greek_01.txt",
    "data/Symbols_tables/greek_01.txt",
    "data/Symbols_tables/latin.txt",
    "data/Symbols_tables/latin.txt",
    "data/Symbols_tables/latin.txt",
    "data/Symbols_tables/digits.txt",
    "data/Symbols_tables/digits.txt",
    "data/Symbols_tables/digits.txt",
    "data/Symbols_tables/runic.txt",
    "data/Symbols_tables/runic.txt",
    "data/Symbols_tables/cuneiform.txt",
    "data/Symbols_tables/zodiac_MS1.txt",
    "data/Symbols_tables/zodiac_MS2.txt",
    "data/Symbols_tables/zodiac_MS3.txt",
    "data/Symbols_tables/zodiac_MS4.txt",
    "data/Symbols_tables/esotericA.txt",
    "data/Symbols_tables/esotericB.txt",
    "data/Symbols_tables/esoteric.txt",
]
font_sizes = [60,60,60,60,60,60,60,60,60,60,60,60,60,60,60,60,60,60,60,60,60,60,60,60,60]
names = [
    "arabic01", 
    "arabic02", 
    "arabic03", 
    "arabic04", 
    "greek01", 
    "greek02", 
    "greek03", 
    "greek04", 
    "greek05", 
    "latin01", 
    "latin02", 
    "latin03", 
    "digits01",
    "digits02",
    "digits03",
    "runic01", 
    "runic02", 
    "cuneiform",
    "zodiac1", 
    "zodiac2", 
    "zodiac3", 
    "zodiac4", 
    "esoteric1", 
    "esoteric1", 
    "esoteric2"
    ]


out_base = "data/symbols/from_font/Symbols_images"
img_size = (64, 64)


print("Generate font symbols images...")
if os.path.exists(out_base):
    shutil.rmtree(out_base)


## ITER ON ALL ALPHABETS
for chartable_file, font, font_size, table_type in zip(chartable_files, fonts, font_sizes, names):

    renderer = CharacterRenderer(font, 
                                image_size=img_size,
                                font_size=font_size)
    
    output_dir = os.path.join(out_base, table_type)
    os.makedirs(output_dir, exist_ok=True)

    # Render ASCII printable characters
    with open(chartable_file, "r") as f:
        for id, line in enumerate(f.readlines()):
            ch_code, ch = line.strip().split(",")
            char = chr(int(ch_code, 16))
            renderer.render_char(char, os.path.join(output_dir, f"symbol_{id:03d}_{ch}.png"))
            # renderer.render_char(ch, os.path.join(output_dir, f"{char}.png"))
    
print("done")