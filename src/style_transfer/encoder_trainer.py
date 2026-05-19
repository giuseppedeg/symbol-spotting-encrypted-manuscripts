import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.models import resnet18
from PIL import Image
import os
import torch.nn.functional as F
from tqdm import tqdm
import csv


class SimCLRDataset(Dataset):
    """
    Dataset for SimCLR. It takes a directory of images.
    For each image, it returns two randomly augmented "views".
    """
    def __init__(self, root_dir, transform):
        self.root_dir = root_dir
        self.transform = transform
        self.image_paths = [os.path.join(root_dir, f) for f in os.listdir(root_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        image = Image.open(image_path).convert('RGB')
        
        # Create two different augmented views of the same image
        view1 = self.transform(image)
        view2 = self.transform(image)
        
        return view1, view2

class SimCLR(nn.Module):
    """
    The SimCLR model consists of a base encoder and a projection head.
    """
    def __init__(self, base_encoder, projection_dim=128):
        super().__init__()
        self.encoder = base_encoder
        # We use the output of the penultimate layer of ResNet
        self.encoder.fc = nn.Identity() 
        
        # Projection head
        self.projection_head = nn.Sequential(
            nn.Linear(512, 512, bias=False), # ResNet18 output is 512
            nn.ReLU(),
            nn.Linear(512, projection_dim, bias=False)
        )

    def forward(self, x):
        h = self.encoder(x)
        z = self.projection_head(h)
        return h, z

def nt_xent_loss(z1, z2, temperature=0.5):
    """
    Normalized Temperature-scaled Cross-Entropy loss for contrastive learning.
    """
    z1 = F.normalize(z1, dim=1)
    z2 = F.normalize(z2, dim=1)
    
    # Concatenate views
    features = torch.cat([z1, z2], dim=0)
    
    # Similarity matrix
    similarity_matrix = F.cosine_similarity(features.unsqueeze(1), features.unsqueeze(0), dim=2)
    
    # Discard self-similarity
    mask = torch.eye(similarity_matrix.shape[0], dtype=torch.bool).to(features.device)
    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1)
    
    # Positive samples are the other view of the same image
    labels = torch.cat([torch.arange(z1.shape[0]), torch.arange(z1.shape[0])], dim=0)
    labels = (labels.unsqueeze(0) == labels.unsqueeze(1)).float().to(features.device)
    labels = labels[~mask].view(labels.shape[0], -1)
    
    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1)
    negatives = similarity_matrix[~labels.bool()].view(labels.shape[0], -1)
    
    logits = torch.cat([positives, negatives], dim=1)
    labels = torch.zeros(logits.shape[0], dtype=torch.long).to(features.device)
    
    logits = logits / temperature
    return nn.CrossEntropyLoss()(logits, labels)

def print_msg(msg, disable_tqdm=False):
    if disable_tqdm:
        print(msg)
    else:
        tqdm.write(msg)


def train_encoder(data_dir, image_size=64, batch_size=32, epochs=100, lr=1e-3, disable_tqdm=False, patience=20, checkpoints="checkpoints", resume_path=None):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Training on {device}")

    # Strong augmentations are key for contrastive learning
    gauss_kernel_size = image_size // 10
    if gauss_kernel_size % 2 == 0:
        gauss_kernel_size += 1
    transform = T.Compose([
        T.RandomResizedCrop(size=image_size, scale=(0.8, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.GaussianBlur(gauss_kernel_size, sigma=(0.1, 2.0)),
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = SimCLRDataset(root_dir=data_dir, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)

    model = SimCLR(base_encoder=resnet18(weights=None)).to(device)

    # fine tuning - load pretrained weights
    if resume_path and os.path.exists(resume_path):
        print(f"Loading weights from {resume_path}...")
        #model.encoder.load_state_dict(torch.load(resume_path, map_location=device))
        model.load_state_dict(torch.load(resume_path, map_location=device))
        print("Weights loaded successfully.")

    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    os.makedirs(checkpoints, exist_ok=True)

    # Initialize CSV logging
    csv_file = os.path.join(checkpoints, 'encoder_training_log.csv')
    with open(csv_file, mode='w', newline='') as file:
        writer = csv.writer(file)
        # writer.writerow(['Epoch', 'Batch', 'Loss'])
        writer.writerow(['Epoch', 'Loss'])

    best_loss = float('inf')
    patience_counter = 0

    # The outer tqdm loop was redundant with the inner one. Removed for clarity.
    for epoch in tqdm(range(epochs), desc="Training", leave=True, disable=disable_tqdm, unit="epoch"):
        total_loss = 0
        
        loop = tqdm(dataloader, desc=f"Epoch [{epoch+1}/{epochs}]", leave=False, disable=disable_tqdm)
        for i, (view1, view2) in enumerate(loop):
            view1, view2 = view1.to(device), view2.to(device)
            
            optimizer.zero_grad()
            
            _, z1 = model(view1)
            _, z2 = model(view2)
            
            loss = nt_xent_loss(z1, z2)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            loop.set_postfix(loss=loss.item())

        # Log to CSV
        with open(csv_file, mode='a', newline='') as file:
            writer = csv.writer(file)
            #writer.writerow([epoch + 1, i + 1, loss.item()])
            writer.writerow([epoch + 1, loss.item()])


        scheduler.step()

        avg_loss = total_loss / len(dataloader)
        
        print_msg(f"Epoch {epoch+1}/{epochs}, Average Loss: {avg_loss:.4f}", disable_tqdm)

        # --- End of Epoch: Best Model & Early Stopping ---
        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            # Save only the encoder part of the model
            #torch.save(model.encoder.state_dict(), os.path.join(checkpoints, 'best_encoder.pth'))
            torch.save(model.state_dict(), os.path.join(checkpoints, 'best_encoder.pth'))
            print_msg(f"New best model saved with loss: {best_loss:.4f}", disable_tqdm)

        else:
            patience_counter += 1
        
        #torch.save(model.encoder.state_dict(), os.path.join(checkpoints, f'last_encoder.pth'))
        torch.save(model.state_dict(), os.path.join(checkpoints, 'last_encoder.pth'))


        if patience_counter >= patience:
            print(f"Early stopping triggered after {epoch+1} epochs.")
            break




if __name__ == '__main__':
    # --- HOW TO TRAIN ---
    # 1. Create a folder (e.g., 'data/training_symbols').
    # 2. Fill it with ALL your training images:
    #    - All clean rendered characters (from 'output/synthetic_clean').
    #    - All character crops extracted from your historical documents.
    # 3. Run this script.
    
    # The path to your combined dataset
    training_data_directory = 'data/symbols/all'
    
    if not os.path.exists(training_data_directory) or not os.listdir(training_data_directory):
        print(f"Error: Training data directory '{training_data_directory}' is empty or does not exist.")
        print("Please create it and fill it with both rendered characters and document symbol crops.")
    else:
        train_encoder(
            data_dir=training_data_directory, 
            checkpoints="checkpoints/sym_encoder",
            lr=1e-3,
            epochs=100, 
            batch_size=32, 
            image_size=64, 
            disable_tqdm=False,
            patience=20
            )
