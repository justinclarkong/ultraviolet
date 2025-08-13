import os
import sys
import importlib.util
from pathlib import Path
from typing import Union
import torch
from omegaconf import OmegaConf

def find_videoseal_package():
    """Find the videoseal package directory in the Python environment."""
    try:
        import videoseal
        return Path(videoseal.__file__).parent
    except ImportError:
        for path in sys.path:
            videoseal_path = Path(path) / "videoseal"
            if videoseal_path.exists() and (videoseal_path / "__init__.py").exists():
                return videoseal_path
        raise FileNotFoundError("Could not locate videoseal package")

def setup_model_from_model_card_fixed(model_card: Union[Path, str] = "videoseal_1.0"):
    """
    Set up a Video Seal model from a model card YAML file.
    This version dynamically finds the videoseal package location.
    
    Args:
        model_card (Path | str): Path to the model card YAML file or name of the model card.
    Returns:
        Videoseal: Loaded model.
    """
    from videoseal.models import build_embedder, build_extractor
    from videoseal.augmentation.augmenter import get_dummy_augmenter
    from videoseal.models import Videoseal
    from videoseal.modules.jnd import JND
    import omegaconf
    import requests
    from urllib.parse import urlparse
    
    videoseal_pkg_dir = find_videoseal_package()
    cards_dir = videoseal_pkg_dir / "cards"
    
    # Default model card
    DEFAULT_CARD = 'videoseal_1.0'
    
    if model_card == 'videoseal':
        model_card = DEFAULT_CARD

    if isinstance(model_card, str):
        available_cards = [card.stem for card in cards_dir.glob('*.yaml')]
        if model_card not in available_cards:
            print(f"Available model cards: {', '.join(available_cards)}")
            raise FileNotFoundError(f"Model card '{model_card}' not found in {cards_dir}")
        model_card_path = cards_dir / f'{model_card}.yaml'
    elif isinstance(model_card, Path):
        if not model_card.exists():
            print(f"Available model cards: {', '.join([card.stem for card in cards_dir.glob('*.yaml')])}")
            raise FileNotFoundError(f"Model card file '{model_card}' not found")
        model_card_path = model_card
    else:
        raise TypeError("Model card must be a string or a Path object")

    with open(model_card_path, 'r') as file:
        config = OmegaConf.load(file)
    
    # Handle different checkpoint path types
    if Path(config.checkpoint_path).is_file():
        ckpt_path = Path(config.checkpoint_path)
    elif str(config.checkpoint_path).startswith("https://huggingface.co/facebook/video_seal/"):
        # Extract the filename from the URL
        checkpoint_url = str(config.checkpoint_path)
        
        # Handle URLs with or without 'resolve/main'
        if "/resolve/" in checkpoint_url:
            fname = os.path.basename(checkpoint_url.split("/resolve/", 1)[1])
        else:
            fname = os.path.basename(checkpoint_url)
        
        try:
            from huggingface_hub import hf_hub_download
            ckpt_path = hf_hub_download(
                repo_id="facebook/video_seal",
                filename=fname
            )
        except ModuleNotFoundError:
            print(
                f"The model path {config.checkpoint_path} seems to be a direct HF path, "
                "but you do not have `huggingface_hub` installed. Install it with "
                "`pip install huggingface_hub` to use this feature."
            )
            raise
    elif is_url(config.checkpoint_path):
        ckpt_path = maybe_download_checkpoint(config.checkpoint_path)
    else:
        raise RuntimeError(f"Path or uri {config.checkpoint_path} is unknown or does not exist")

    return setup_model_fixed(config, ckpt_path)

def setup_model_fixed(config, ckpt_path):
    """
    Set up a Video Seal model from a configuration and checkpoint file.
    """
    from videoseal.models import build_embedder, build_extractor
    from videoseal.augmentation.augmenter import get_dummy_augmenter
    from videoseal.models import Videoseal
    from videoseal.modules.jnd import JND
    import omegaconf
    
    args = config.args

    # Prepare some args for backward compatibility
    if "img_size_proc" in args:
        args.img_size = args.img_size_proc
    else:
        args.img_size = args.img_size_extractor

    if "hidden_size_multiplier" in args:
        args.hidden_size_multiplier = args.hidden_size_multiplier
    else:
        args.hidden_size_multiplier = 2

    embedder = build_embedder(config.embedder.model, config.embedder.params, args.nbits, args.hidden_size_multiplier)
    extractor = build_extractor(config.extractor.model, config.extractor.params, args.img_size, args.nbits)
    augmenter = get_dummy_augmenter()  # does nothing

    if args.attenuation.lower().startswith("jnd"):
        attenuation_cfg = omegaconf.OmegaConf.load(args.attenuation_config)
        attenuation = JND(**attenuation_cfg[args.attenuation])
    else:
        attenuation = None

    wam = Videoseal(
        embedder,
        extractor,
        augmenter,
        attenuation=attenuation,
        scaling_w=args.scaling_w,
        scaling_i=args.scaling_i,
        img_size=args.img_size,
        chunk_size=args.videoseal_chunk_size,
        step_size=args.videoseal_step_size
    )

    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=True)
        msg = wam.load_state_dict(checkpoint['model'], strict=False)
        print(f"Model loaded successfully from {ckpt_path} with message: {msg}")
    else:
        raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt_path}")

    return wam

def is_url(string):
    """Check if string is a valid URL."""
    try:
        from urllib.parse import urlparse
        result = urlparse(string)
        return all([result.scheme, result.netloc])
    except ValueError:
        return False

def maybe_download_checkpoint(url):
    """Download checkpoint from URL if not already cached."""
    import requests
    from urllib.parse import urlparse
    
    try:
        basename = urlparse(url).path.split("/")[-1]
        os.makedirs("ckpts", exist_ok=True)
        filename = os.path.abspath(os.path.join("ckpts", basename))

        if os.path.exists(filename):
            print(f"File {filename} exists, skipping download")
            return filename

        response = requests.get(url)
        response.raise_for_status()
        with open(filename, 'wb') as file:
            file.write(response.content)
        print(f"File {url} downloaded successfully to {filename}")
    except requests.exceptions.RequestException as e:
        print(f"Error downloading file: {e}")

    return filename

if __name__ == "__main__":
    model = setup_model_from_model_card_fixed("videoseal_1.0")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    model.compile()
    print(f"{type(model)} loaded and compiled successfully on {device}")