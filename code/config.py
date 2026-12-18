"""Shared configuration for SKIN.AI v2 (Paper 4). Pure stdlib so it imports both locally and on Kaggle."""
import os

SEED = 42
N_FOLDS = 5
FINE_MIN_TRAIN = 40          # a disease gets its own fine-level class if it has >= 40 images in the official training split
IMG_CACHE_SHORT = 448        # cached images: shorter side resized to 448 px (aspect kept)
IMG_SIZE = 384               # network input (random-resized crop in training, centre crop + resize at test)

# Main classes exactly as released (8). Order fixed for reproducibility.
MAIN_CLASSES = [
    "Infectious Disorders", "Inflammatory Disorders", "Pigmentary Disorders", "Skin Appendages Disorders",
    "Other skin disorders", "Keratanisation Disorders", "Neoplasms and tumors", "No Definite Diagnosis",
]
# Sub classes exactly as released (19, including the 'hybrid' co-occurrence subclasses).
SUB_CLASSES = [
    "Infectious skin conditions -Fungal", "Pigmentary Disorders", "Inflammatory skin diseases (Eczema and Dermatitis)",
    "Inflammatory skin diseases (Other)", "Inflammatory skin diseases (Psoriasis and Lichenoid disorders)",
    "Sebacious Glands and Acneiform Disorders", "Infectious skin conditions -Parasitic",
    "Infectious skin conditions -Bacterial", "Other skin disorders", "Hair Disorders",
    "Infectious skin conditions -Viral", "Inflammatory skin diseases + Infectious skin conditions -Bacterial",
    "Keratanisation Disorders", "Neoplasms and tumors", "No Definite Diagnosis",
    "Infectious skin conditions -Parasitic +  Infectious skin conditions -Bacterial",
    "Infectious skin conditions -Fungal + Infectious skin conditions -Bacterial",
    "Inflammatory skin diseases + Infectious skin conditions -Fungal", "Infectious skin conditions -Leprosy",
]

# 49 released body-part columns -> 12 regions a user can tap in the app.
REGIONS = ["face", "scalp", "neck", "trunk", "axilla", "groin_genital", "buttock_perianal",
           "upper_limb", "hand", "lower_limb", "foot", "nail_mucosa"]
def site_to_region(site: str) -> str:
    s = site.lower()
    if s.startswith("nails") or "mucous" in s or "tongue" in s or "lips" in s:
        return "nail_mucosa"
    if "scalp" in s:
        return "scalp"
    if s.startswith("head"):
        return "face"
    if s == "neck":
        return "neck"
    if "armpit" in s:
        return "axilla"
    if "genital" in s or "groin" in s:
        return "groin_genital"
    if "buttock" in s or "perianal" in s:
        return "buttock_perianal"
    if "hands" in s or "palms" in s or "wrists" in s:
        return "hand"
    if s.startswith("upper extremities"):
        return "upper_limb"
    if "feet" in s or "soles" in s or "toes" in s or "ankles" in s:
        return "foot"
    if s.startswith("lower extremities") or "knees" in s or "calves" in s:
        return "lower_limb"
    return "trunk"   # back, chest, abdomen, navel, breasts, lower back

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
