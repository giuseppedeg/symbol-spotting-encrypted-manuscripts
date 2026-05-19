from src.style_transfer.encoder_DANN_trainer import train_encoder

train_encoder(
    font_dir='data/symbols/from_font/generated_symbols', 
    manuscript_dir='data/symbols/from_docs/extracted_symbols',
    backbone='resnet50', # resnet10 | resnet50
    mode='full',
    epochs=350,
    warmup_epochs=0,  # two-stage training, first only classifier, then encoder + classifier
    batch_size=192, #128 | 192
    img_size=64,
    checkpoints="~checkpoints/sym_encoder_SimCLR+DANN_09_02",
    lr=1e-3,
    disable_tqdm=False,
    patience=25
)
    
# ## Fine-tuning
# train_dann(
#     font_dir='data/symbols/from_font/generated_symbols', 
#     manuscript_dir='data/symbols/from_docs/extracted_symbols',
#     epochs=100,             # Le nuove epoche
#     batch_size=128,
#     img_size=64,
#     checkpoints="~checkpoints/sym_encoder_dann_finetuning", # Nuova cartella o stessa
#     lr=5e-4,               # LR leggermente più basso per il fine-tuning
#     disable_tqdm=False,
#     patience=25,
#     resume_path="~checkpoints/sym_encoder_dann_OK/last_encoder.pth"
# )