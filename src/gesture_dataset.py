from sklearn.model_selection import train_test_split
from torch.utils.data import Subset
from torchvision import datasets, transforms

def get_transforms():
        train_transform = transforms.Compose ([
        transforms.Resize((224,224)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        eval_transform = transforms.Compose([
                transforms.Resize((224,224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])
        ])

        return train_transform, eval_transform

        


if __name__ == "__main__":
    train_transform, eval_transform = get_transforms()
    print(train_transform)
    print(eval_transform)