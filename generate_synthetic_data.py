"""
Synthetic Handwriting Data Generator
====================================
Renders English words as grayscale images with handwriting-like distortions
(varied fonts, rotation, noise, blur). Outputs a ready-to-train dataset
with images/ directory and labels.txt file.

Usage:
    python generate_synthetic_data.py --output_dir data/synthetic --num_samples 5000
"""

import os
import random
import argparse
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter


# ---------------------------------------------------------------------------
# Built-in English word corpus (~450 words, no network required)
# ---------------------------------------------------------------------------
WORD_LIST = [
    # High-frequency English
    "the", "of", "and", "to", "in", "a", "is", "that", "for", "it",
    "was", "on", "are", "as", "with", "his", "they", "be", "at", "one",
    "have", "this", "from", "or", "had", "by", "not", "but", "what", "all",
    "were", "we", "when", "your", "can", "said", "there", "each", "which",
    "she", "do", "how", "their", "if", "will", "up", "other", "about", "out",
    "many", "then", "them", "these", "so", "some", "her", "would", "make",
    "like", "him", "into", "time", "has", "look", "two", "more", "write",
    "go", "see", "number", "no", "way", "could", "people", "my", "than",
    "first", "water", "been", "call", "who", "oil", "its", "find", "long",
    "down", "day", "did", "get", "come", "made", "after", "back", "little",
    "only", "round", "man", "year", "came", "show", "every", "good", "me",
    "give", "our", "under", "name", "very", "through", "just", "form",
    "much", "great", "think", "say", "help", "low", "line", "before",
    "turn", "cause", "same", "mean", "differ", "move", "right", "boy",
    "old", "too", "does", "tell", "sentence", "set", "three", "want",
    "air", "well", "also", "play", "small", "end", "put", "home", "read",
    "hand", "port", "large", "spell", "add", "even", "land", "here",
    "must", "big", "high", "such", "follow", "act", "why", "ask", "men",
    "change", "went", "light", "kind", "off", "need", "house", "picture",
    "try", "us", "again", "animal", "point", "mother", "world", "near",
    "build", "self", "earth", "father", "head", "stand", "own", "page",
    "should", "country", "found", "answer", "school", "grow", "study",
    "still", "learn", "plant", "cover", "food", "sun", "four", "between",
    "state", "keep", "eye", "never", "last", "let", "thought", "city",
    "tree", "cross", "farm", "hard", "start", "might", "story", "saw",
    "far", "sea", "draw", "left", "late", "run", "while", "press", "close",
    "night", "real", "life", "few", "north", "open", "seem", "together",
    "next", "white", "children", "begin", "got", "walk", "example", "ease",
    "paper", "group", "always", "music", "those", "both", "mark", "often",
    "letter", "until", "mile", "river", "car", "feet", "care", "second",
    "book", "carry", "took", "rain", "eat", "room", "friend", "began",
    "idea", "fish", "mountain", "stop", "once", "base", "hear", "horse",
    "cut", "sure", "watch", "color", "face", "wood", "main", "enough",
    "plain", "girl", "usual", "young", "ready", "above", "ever", "red",
    "list", "though", "feel", "talk", "bird", "soon", "body", "dog",
    "family", "direct", "pose", "leave", "song", "measure", "door",
    "product", "black", "short", "class", "wind", "question", "happen",
    "complete", "ship", "area", "half", "rock", "order", "fire", "south",
    "problem", "piece", "told", "knew", "pass", "since", "top", "whole",
    "king", "space", "heard", "best", "hour", "better", "true", "during",
    "hundred", "five", "remember", "step", "early", "hold", "west",
    "ground", "interest", "reach", "fast", "verb", "sing", "listen", "six",
    "table", "travel", "less", "morning", "ten", "simple", "several",
    "toward", "war", "lay", "against", "pattern", "slow", "center", "love",
    "person", "money", "serve", "appear", "road", "map", "science", "rule",
    "govern", "pull", "cold", "notice", "voice", "unit", "power", "town",
    "fine", "certain", "fly", "fall", "lead", "cry", "dark", "machine",
    "note", "wait", "plan", "figure", "star", "box", "noun", "field",
    "rest", "correct", "able", "pound", "done", "beauty", "drive", "stood",
    "contain", "front", "teach", "week", "final", "gave", "green", "oh",
    "quick", "develop", "ocean", "warm", "free", "minute", "strong",
    "special", "mind", "behind", "clear", "tail", "produce", "fact",
    "street", "inch", "nothing", "course", "stay", "wheel", "full",
    "force", "blue", "object", "decide", "surface", "deep", "moon",
    "island", "foot", "system", "busy", "test", "record", "boat", "common",
    "gold", "possible", "plane", "dry", "wonder", "laugh", "thousand",
    "ago", "ran", "check", "game", "shape", "hot", "miss", "brought",
    "heat", "snow", "tire", "bring", "yes", "distant", "fill", "east",
    "paint", "language", "among", "grand", "ball", "yet", "wave", "drop",
    "heart", "present", "heavy", "dance", "engine", "position", "arm",
    "wide", "sail", "material", "size", "vary", "settle", "speak",
    "weight", "general", "ice", "matter", "circle", "pair", "include",
    "divide", "syllable", "felt", "perhaps", "pick", "sudden", "count",
    "reason", "length", "represent", "art", "subject", "region", "energy",
    "probable", "bed", "brother", "egg", "ride", "cell", "believe",
    "fraction", "forest", "sit", "race", "window", "store", "summer",
    "train", "sleep", "prove", "lone", "exercise", "wall", "catch",
    "mount", "wish", "sky", "board", "joy", "winter", "month", "written",
    "wild", "instrument", "kept", "glass", "grass", "cow", "cloud",
    "quiet", "stone", "tiny", "climb", "cool", "design", "poor", "lot",
    "experiment", "bottom", "key", "iron", "single", "stick", "flat",
    "twenty", "skin", "smile", "crease", "hole", "jump", "baby", "eight",
    "village", "meet", "root", "buy", "raise", "solve", "metal", "whether",
    "push", "seven", "paragraph", "third", "shall", "held", "hair",
    "describe", "cook", "floor", "either", "result", "burn", "hill",
    "safe", "cat", "century", "consider", "type", "law", "bit", "coast",
    "copy", "phrase", "silent", "tall", "sand", "soil", "roll", "temperature",
    "finger", "industry", "value", "fight", "lie", "beat", "excite",
    "natural", "view", "sense", "capital", "chair", "danger", "fruit",
    "rich", "thick", "soldier", "process", "operate", "practice",
    "separate", "difficult", "doctor", "please", "protect", "noon", "crop",
    "modern", "element", "hit", "student", "corner", "party", "supply",
    "bone", "rail", "imagine", "provide", "agree", "thus", "gentle",
    "woman", "captain", "guess", "necessary", "sharp", "wing", "create",
    "neighbor", "wash", "bat", "rather", "crowd", "corn", "compare",
    "poem", "string", "bell", "depend", "meat", "rub", "tube", "famous",
    "dollar", "stream", "fear", "sight", "thin", "triangle", "planet",
    "hurry", "chief", "colony", "clock", "mine", "tie", "enter", "major",
    "fresh", "search", "send", "yellow", "gun", "allow", "print", "dead",
    "spot", "desert", "suit", "current", "lift", "rose", "arrive",
    "master", "track", "parent", "shore", "division", "sheet", "substance",
    "favor", "connect", "post", "spend", "chord", "fat", "glad", "original",
    "share", "station", "dad", "bread", "charge", "proper", "bar", "offer",
    "segment", "slave", "duck", "instant", "market", "degree", "populate",
    "education", "dear", "enemy", "reply", "drink", "occur", "support",
    "speech", "nature", "range", "steam", "motion", "path", "liquid",
    "violet", "meant", "quotient", "teeth", "shell", "neck",
    # Mixed case & digits for vocabulary coverage
    "Hello", "World", "Python", "Apple", "Google", "Monday", "January",
    "March", "Friday", "Sunday", "North", "South", "East", "West",
    "Red", "Blue", "Green", "Black", "White", "Brown", "Pink",
    "abc", "xyz", "test123", "v2", "3D", "AI", "OK", "Mr", "Dr",
]


def find_system_fonts():
    """Discover available fonts on macOS."""
    font_dirs = [
        "/System/Library/Fonts/Supplemental/",
        "/System/Library/Fonts/",
        "/Library/Fonts/",
    ]
    font_names = [
        "Arial.ttf", "Arial Bold.ttf", "Arial Italic.ttf",
        "Times New Roman.ttf", "Times New Roman Bold.ttf",
        "Georgia.ttf", "Georgia Bold.ttf", "Georgia Italic.ttf",
        "Verdana.ttf", "Verdana Bold.ttf",
        "Courier New.ttf", "Courier New Bold.ttf",
        "Trebuchet MS.ttf", "Trebuchet MS Bold.ttf",
        "Comic Sans MS.ttf", "Comic Sans MS Bold.ttf",
        "Bradley Hand Bold.ttf",
        "Noteworthy.ttc",
        "American Typewriter.ttc",
        "Snell Roundhand.ttc",
    ]

    found = []
    for d in font_dirs:
        for name in font_names:
            path = os.path.join(d, name)
            if os.path.exists(path):
                found.append(path)
    return found if found else None


def generate_word_image(word, img_height=32, fonts=None):
    """
    Render a single word as a grayscale image with random distortions.

    Returns a PIL Image of shape (img_height, variable_width).
    """
    # --- Font ---
    font_size = random.randint(20, 28)
    font = None
    if fonts:
        try:
            font = ImageFont.truetype(random.choice(fonts), font_size)
        except (OSError, IOError):
            font = ImageFont.load_default()
    if font is None:
        font = ImageFont.load_default()

    # --- Measure text ---
    dummy = Image.new("L", (1, 1), 255)
    bbox = ImageDraw.Draw(dummy).textbbox((0, 0), word, font=font)
    text_w = bbox[2] - bbox[0] + random.randint(4, 10)
    text_h = bbox[3] - bbox[1] + random.randint(4, 10)

    # --- Canvas ---
    pad_x = random.randint(6, 16)
    pad_y = random.randint(4, 10)
    canvas_w = text_w + pad_x
    canvas_h = text_h + pad_y
    bg = random.randint(220, 255)
    img = Image.new("L", (canvas_w, canvas_h), bg)
    draw = ImageDraw.Draw(img)

    # --- Draw text ---
    x = random.randint(2, max(3, pad_x - 2))
    y = random.randint(2, max(3, pad_y - 2))
    ink = random.randint(0, 60)
    draw.text((x, y), word, fill=ink, font=font)

    # --- Random rotation ---
    angle = random.uniform(-3.0, 3.0)
    img = img.rotate(angle, resample=Image.BILINEAR, expand=False, fillcolor=bg)

    # --- Gaussian noise ---
    arr = np.array(img, dtype=np.float32)
    noise_std = random.uniform(2.0, 8.0)
    arr = np.clip(arr + np.random.normal(0, noise_std, arr.shape), 0, 255)
    img = Image.fromarray(arr.astype(np.uint8))

    # --- Occasional blur ---
    if random.random() < 0.3:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))

    # --- Resize to target height ---
    w, h = img.size
    new_w = max(1, int(w * img_height / h))
    img = img.resize((new_w, img_height), Image.BILINEAR)

    return img


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Generate a synthetic handwriting dataset"
    )
    parser.add_argument("--output_dir", type=str, default="data/synthetic",
                        help="Output directory (default: data/synthetic)")
    parser.add_argument("--num_samples", type=int, default=5000,
                        help="Number of word images to generate")
    parser.add_argument("--img_height", type=int, default=32,
                        help="Target image height in pixels")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    images_dir = os.path.join(args.output_dir, "images")
    os.makedirs(images_dir, exist_ok=True)

    fonts = find_system_fonts()
    print(f"Found {len(fonts)} system fonts" if fonts else "Using default font")

    labels_path = os.path.join(args.output_dir, "labels.txt")
    with open(labels_path, "w") as f:
        for i in range(args.num_samples):
            word = random.choice(WORD_LIST)
            img = generate_word_image(word, img_height=args.img_height, fonts=fonts)
            fname = f"word_{i:05d}.png"
            img.save(os.path.join(images_dir, fname))
            f.write(f"{fname}\t{word}\n")

            if (i + 1) % 1000 == 0:
                print(f"  [{i+1}/{args.num_samples}] generated")

    print(f"\nDone — {args.num_samples} images written to '{args.output_dir}/'")
    print(f"  Images : {images_dir}/")
    print(f"  Labels : {labels_path}")


if __name__ == "__main__":
    main()
