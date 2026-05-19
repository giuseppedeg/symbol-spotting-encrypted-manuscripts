from src.style_transfer.encoder_DANN_trainer import train_encoder

train_encoder(
    font_dir='data/symbols/from_font/generated_symbols', 
    manuscript_dir='data/symbols/from_docs/extracted_symbols',
    backbone='resnet50', # resnet10 | resnet50
    mode='font_supervised',
    epochs=250,
    batch_size=128,
    img_size=64,
    checkpoints="~checkpoints/encoder_ResNet50",
    lr=1e-3,
    disable_tqdm=False,
    patience=25
)