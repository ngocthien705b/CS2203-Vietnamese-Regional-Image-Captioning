import kagglehub

# Download latest version
path = kagglehub.model_download("tranngocthien/dual-vit-gpt2-vietnamese-for-regional-img-caption/transformers/default")

print("Path to model files:", path)