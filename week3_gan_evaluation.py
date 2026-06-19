"""
Week 3 Assignment: GAN Evaluation Pipeline
============================================
This script combines the models from Week 1 (Classifier) and Week 2 (GAN)
to perform the following:

1. Use the Generator model to generate an image of a digit
2. Use the Discriminator to check how probable the digit is to lie in the
   original dataset (how realistic the digit looks)
3. Use the Classifier to output which digit the generated image looks like
   with its probability
4. Loop through steps 1-3 to generate 9 such digits and create a 3×3 plot

Note: This script trains the models from scratch (same architectures and
      hyperparameters as in the original notebooks) and then runs the
      evaluation pipeline.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.datasets as datasets
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import os
import ssl

# Fix for macOS SSL certificate errors when downloading datasets
ssl._create_default_https_context = ssl._create_unverified_context


# =============================================================================
# 1. Model Definitions
# =============================================================================

# --- Week 2 GAN models ---

class Discriminator(nn.Module):
    """Discriminator from Week 2 GAN assignment.
    Takes a flattened 28×28 image (784 features) and outputs a single
    probability indicating whether the image is real (close to 1) or
    fake (close to 0).
    """
    def __init__(self, in_features):
        super().__init__()
        self.disc = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.LeakyReLU(0.1),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.disc(x)


class Generator(nn.Module):
    """Generator from Week 2 GAN assignment.
    Takes a noise vector of size z_dim and produces a flattened 28×28
    image (784 features) with pixel values in [-1, 1] (thanks to Tanh).
    """
    def __init__(self, z_dim, img_dim):
        super().__init__()
        self.gen = nn.Sequential(
            nn.Linear(z_dim, 256),
            nn.LeakyReLU(0.1),
            nn.Linear(256, img_dim),
            nn.Tanh(),  # Ensures output pixels are between -1 and 1
        )

    def forward(self, x):
        return self.gen(x)


# --- Week 1 Classifier model ---

class MNISTClassifier(nn.Module):
    """Simple NN classifier from Week 1 assignment.
    Flatten → Linear(784, hidden) → Linear(hidden, 10)
    """
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.layer_stack = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=input_shape, out_features=hidden_units),
            nn.Linear(in_features=hidden_units, out_features=output_shape),
        )

    def forward(self, x):
        return self.layer_stack(x)


# =============================================================================
# 2. Hyperparameters & Setup
# =============================================================================

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# GAN hyperparameters (from Week 2)
lr_gan = 3e-4
z_dim = 64
image_dim = 28 * 28 * 1  # 784
batch_size_gan = 32
num_epochs_gan = 50

# Classifier hyperparameters (from Week 1)
lr_classifier = 0.1
batch_size_classifier = 32
num_epochs_classifier = 3
hidden_units = 10
num_classes = 10

# Class names for MNIST digits
class_names = [
    "0 - zero", "1 - one", "2 - two", "3 - three", "4 - four",
    "5 - five", "6 - six", "7 - seven", "8 - eight", "9 - nine",
]


# =============================================================================
# 3. Train the GAN (Generator + Discriminator)
# =============================================================================

print("\n" + "=" * 60)
print("Training GAN (Generator + Discriminator)...")
print("=" * 60)

# Initialize GAN networks
disc = Discriminator(image_dim).to(device)
gen = Generator(z_dim, image_dim).to(device)

# GAN data transforms — normalise to [-1, 1] to match Tanh output
gan_transforms = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),
])

gan_dataset = datasets.MNIST(root="dataset/", transform=gan_transforms, download=True)
gan_loader = DataLoader(gan_dataset, batch_size=batch_size_gan, shuffle=True)

# Optimizers and loss
opt_disc = optim.Adam(disc.parameters(), lr=lr_gan)
opt_gen = optim.Adam(gen.parameters(), lr=lr_gan)
criterion_gan = nn.BCELoss()

# Training loop
for epoch in range(num_epochs_gan):
    for batch_idx, (real, _) in enumerate(gan_loader):
        real = real.view(-1, 784).to(device)
        current_batch_size = real.shape[0]

        # --- Train Discriminator ---
        noise = torch.randn(current_batch_size, z_dim).to(device)
        fake = gen(noise)

        disc_real = disc(real).view(-1)
        lossD_real = criterion_gan(disc_real, torch.ones_like(disc_real))

        disc_fake = disc(fake).view(-1)
        lossD_fake = criterion_gan(disc_fake, torch.zeros_like(disc_fake))

        lossD = (lossD_real + lossD_fake) / 2
        disc.zero_grad()
        lossD.backward(retain_graph=True)
        opt_disc.step()

        # --- Train Generator ---
        output = disc(fake).view(-1)
        lossG = criterion_gan(output, torch.ones_like(output))
        gen.zero_grad()
        lossG.backward()
        opt_gen.step()

    if epoch % 10 == 0 or epoch == num_epochs_gan - 1:
        print(f"  Epoch [{epoch}/{num_epochs_gan}]  Loss D: {lossD:.4f}, Loss G: {lossG:.4f}")

print("GAN training complete!\n")


# =============================================================================
# 4. Train the Classifier
# =============================================================================

print("=" * 60)
print("Training Classifier...")
print("=" * 60)

# Classifier data (original ToTensor, pixel range [0, 1])
classifier_train_data = datasets.MNIST(root="data", train=True, download=True,
                                        transform=transforms.ToTensor())
classifier_test_data = datasets.MNIST(root="data", train=False, download=True,
                                       transform=transforms.ToTensor())

train_dataloader = DataLoader(classifier_train_data, batch_size=batch_size_classifier,
                               shuffle=True)
test_dataloader = DataLoader(classifier_test_data, batch_size=batch_size_classifier,
                              shuffle=False)

torch.manual_seed(42)
classifier = MNISTClassifier(
    input_shape=784,
    hidden_units=hidden_units,
    output_shape=num_classes,
).to(device)

loss_fn_classifier = nn.CrossEntropyLoss()
optimizer_classifier = optim.SGD(params=classifier.parameters(), lr=lr_classifier)


def accuracy_fn(y_true, y_pred):
    correct = torch.eq(y_true, y_pred).sum().item()
    return (correct / len(y_pred)) * 100


for epoch in range(num_epochs_classifier):
    # Train
    classifier.train()
    train_loss, train_acc = 0, 0
    for X, y in train_dataloader:
        X, y = X.to(device), y.to(device)
        y_pred = classifier(X)
        loss = loss_fn_classifier(y_pred, y)
        train_loss += loss
        train_acc += accuracy_fn(y, y_pred.argmax(dim=1))
        optimizer_classifier.zero_grad()
        loss.backward()
        optimizer_classifier.step()
    train_loss /= len(train_dataloader)
    train_acc /= len(train_dataloader)

    # Test
    classifier.eval()
    test_loss, test_acc = 0, 0
    with torch.inference_mode():
        for X, y in test_dataloader:
            X, y = X.to(device), y.to(device)
            test_pred = classifier(X)
            test_loss += loss_fn_classifier(test_pred, y)
            test_acc += accuracy_fn(y, test_pred.argmax(dim=1))
        test_loss /= len(test_dataloader)
        test_acc /= len(test_dataloader)

    print(f"  Epoch {epoch}: Train loss={train_loss:.4f}, "
          f"Train acc={train_acc:.2f}% | "
          f"Test loss={test_loss:.4f}, Test acc={test_acc:.2f}%")

print("Classifier training complete!\n")


# =============================================================================
# 5. Evaluation Pipeline — Generate, Discriminate, Classify
# =============================================================================

print("=" * 60)
print("Running Evaluation Pipeline...")
print("=" * 60)

gen.eval()
disc.eval()
classifier.eval()

num_samples = 9
nrows, ncols = 3, 3

# Generate 9 images
with torch.no_grad():
    noise = torch.randn(num_samples, z_dim).to(device)
    generated_images = gen(noise)  # shape: (9, 784), range [-1, 1]

    # Get discriminator probabilities (how realistic each image is)
    disc_probs = disc(generated_images).view(-1)  # shape: (9,)

    # Prepare images for the classifier:
    # Generator outputs in [-1, 1] (Normalize((0.5,),(0.5,)) range)
    # Classifier expects [0, 1] (ToTensor() range)
    # To convert: pixel_01 = (pixel_tanh + 1) / 2
    images_for_classifier = (generated_images + 1) / 2  # now [0, 1]
    images_for_classifier = images_for_classifier.view(-1, 1, 28, 28)

    # Classify
    logits = classifier(images_for_classifier)
    probs = torch.softmax(logits, dim=1)
    pred_probs, pred_classes = probs.max(dim=1)

# =============================================================================
# 6. Plot the 3×3 grid
# =============================================================================

fig, axes = plt.subplots(nrows, ncols, figsize=(10, 10))
fig.suptitle("Generated Digits — GAN + Discriminator + Classifier",
             fontsize=16, fontweight="bold")

for i in range(num_samples):
    row, col = divmod(i, ncols)
    ax = axes[row][col]

    # Convert generated image to displayable format
    img = generated_images[i].cpu().reshape(28, 28)
    # Rescale from [-1,1] to [0,1] for display
    img = (img + 1) / 2

    ax.imshow(img, cmap="gray")

    # Extract info
    d_prob = disc_probs[i].item()
    pred_label = class_names[pred_classes[i].item()]
    pred_conf = pred_probs[i].item() * 100

    # Build title
    title = (
        f"Predicted: {pred_label}\n"
        f"Classifier Conf: {pred_conf:.1f}%\n"
        f"Discriminator (real): {d_prob:.4f}"
    )
    ax.set_title(title, fontsize=9)
    ax.axis("off")

plt.tight_layout()

# Save the figure
output_path = os.path.join(os.path.dirname(__file__), "week3_evaluation_plot.png")
plt.savefig(output_path, dpi=150, bbox_inches="tight")
print(f"\nPlot saved to: {output_path}")
plt.show()
print("\nDone!")
