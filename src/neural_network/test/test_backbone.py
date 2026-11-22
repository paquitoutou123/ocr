import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn

# L'import du backbone peut échouer à cause de bugs dans les dépendances.
# On capture l'erreur pour que le test puisse s'exécuter et rapporter les problèmes.
try:
    from src.neural_network.layout_analysis.backbone import Bottleneck, CustomResNet, Backbone
    IMPORT_OK = True
    IMPORT_ERROR = None
except Exception as e:
    IMPORT_OK = False
    IMPORT_ERROR = e
    Bottleneck = CustomResNet = Backbone = None


def import_test():
    """Vérifie que le module backbone peut être importé sans erreur."""
    if IMPORT_OK:
        print("Import du backbone : OK")
        return True
    else:
        print(f"ÉCHEC import backbone : {type(IMPORT_ERROR).__name__} : {IMPORT_ERROR}")
        return False


def bottleneck_instantiation_test():
    """Vérifie que Bottleneck peut être instancié (intern_channels=64, special=0)."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        bottleneck = Bottleneck(64, 0)
        print("Bottleneck instancié avec succès")
        return True
    except Exception as e:
        print(f"ÉCHEC instanciation Bottleneck : {type(e).__name__} : {e}")
        return False


def bottleneck_regular_forward_test():
    """Bloc simple (special=0) : in=out=4*intern_channels=256, stride=1, pas de projection."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        bottleneck = Bottleneck(64, 0)
        # entrée : batch=2, channels=256 (4*intern_channels), hauteur=16, largeur=16
        x = torch.randn(2, 256, 16, 16)
        out = bottleneck.forward(x)
        print(f"Bottleneck special=0 forward OK, shape de sortie : {tuple(out.shape)}")
        return True
    except Exception as e:
        print(f"ÉCHEC forward Bottleneck special=0 : {type(e).__name__} : {e}")
        return False


def bottleneck_layer1_first_block_test():
    """Premier bloc de layer1 (special=2) : in=intern_channels=64 (sortie du stem), out=4*intern_channels=256."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        bottleneck = Bottleneck(64, 2)
        # entrée : batch=2, channels=64 (sortie du stem), hauteur=16, largeur=16
        x = torch.randn(2, 64, 16, 16)
        out = bottleneck.forward(x)
        print(f"Bottleneck special=2 forward OK, shape de sortie : {tuple(out.shape)}")
        return True
    except Exception as e:
        print(f"ÉCHEC forward Bottleneck special=2 : {type(e).__name__} : {e}")
        return False


def bottleneck_downsample_forward_test():
    """Premier bloc des layers 2-4 (special=1) : in=2*intern_channels, out=4*intern_channels, stride=2."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        bottleneck = Bottleneck(128, 1)  # comme le premier bloc de layer2 de ResNet-50
        # entrée : batch=2, channels=256 (=2*intern_channels), hauteur=16, largeur=16
        x = torch.randn(2, 256, 16, 16)
        out = bottleneck.forward(x)
        print(f"Bottleneck special=1 forward OK, shape de sortie : {tuple(out.shape)}")
        return True
    except Exception as e:
        print(f"ÉCHEC forward Bottleneck special=1 : {type(e).__name__} : {e}")
        return False


def custom_resnet_instantiation_test():
    """Vérifie que CustomResNet peut être instancié sans erreur."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        net = CustomResNet()
        print("CustomResNet instancié avec succès")
        return True
    except Exception as e:
        print(f"ÉCHEC instanciation CustomResNet : {type(e).__name__} : {e}")
        return False


def custom_resnet_stem_forward_test():
    """Teste le stem_forward de CustomResNet avec une image 4D (batch, 3, H, W)."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        net = CustomResNet()
        # entrée : batch=2, canaux=3 (RGB), hauteur=64, largeur=64
        x = torch.randn(2, 3, 64, 64)
        out = net.stem_forward(x)
        print(f"CustomResNet stem_forward OK, shape de sortie : {tuple(out.shape)}")
        return True
    except Exception as e:
        print(f"ÉCHEC stem_forward CustomResNet : {type(e).__name__} : {e}")
        return False


def custom_resnet_stem_then_layer2_test():
    """Chaîne stem -> layer2 : le stem sort 64 canaux, le premier bloc de layer2
    (special=2) doit donc accepter 64 canaux en entrée (comme dans ResNet-50)."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        net = CustomResNet()
        x = torch.randn(2, 3, 64, 64)
        stem_out = net.stem_forward(x)
        print(f"  stem_forward shape : {tuple(stem_out.shape)}")
        # le premier bloc de layer2 (special=2) reçoit les 64 canaux du stem
        out = net.special_bloc_layer2(stem_out)
        print(f"  special_bloc_layer2 shape : {tuple(out.shape)}")
        # puis les blocs simples (special=0) enchaînent en 256 canaux
        out = net.simple_bloc_layer2(out)
        print(f"Chaîne stem -> layer2 OK, shape de sortie : {tuple(out.shape)}")
        return True
    except Exception as e:
        print(f"ÉCHEC chaîne stem -> layer2 : {type(e).__name__} : {e}")
        return False


def custom_resnet_full_forward_test():
    """Teste le forward complet de CustomResNet : doit retourner une liste
    [sortie layer3, sortie layer4, sortie layer5]."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        net = CustomResNet()
        x = torch.randn(2, 3, 64, 64)
        out = net.forward(x)
        assert isinstance(out, list) and len(out) == 3, f"attendu une liste de 3 tenseurs, reçu {type(out)}"
        shapes = [tuple(t.shape) for t in out]
        print(f"CustomResNet forward OK, liste de {len(out)} sorties : {shapes}")
        return True
    except Exception as e:
        print(f"ÉCHEC forward CustomResNet : {type(e).__name__} : {e}")
        return False


def backbone_instantiation_test():
    """Vérifie que Backbone peut être instancié sans erreur."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        backbone = Backbone()
        print("Backbone instancié avec succès")
        return True
    except Exception as e:
        print(f"ÉCHEC instanciation Backbone : {type(e).__name__} : {e}")
        return False


def run_all_tests():
    print("=== Tests du backbone ===\n")

    results = {}
    results["import"] = import_test()
    print()
    results["bottleneck_instantiation"] = bottleneck_instantiation_test()
    print()
    results["bottleneck_regular_forward"] = bottleneck_regular_forward_test()
    print()
    results["bottleneck_layer1_first_block"] = bottleneck_layer1_first_block_test()
    print()
    results["bottleneck_downsample_forward"] = bottleneck_downsample_forward_test()
    print()
    results["custom_resnet_instantiation"] = custom_resnet_instantiation_test()
    print()
    results["custom_resnet_stem_forward"] = custom_resnet_stem_forward_test()
    print()
    results["custom_resnet_stem_then_layer2"] = custom_resnet_stem_then_layer2_test()
    print()
    results["custom_resnet_full_forward"] = custom_resnet_full_forward_test()
    print()
    results["backbone_instantiation"] = backbone_instantiation_test()

    print("\n=== Résumé ===")
    for name, ok in results.items():
        status = "OK" if ok else "ÉCHEC"
        print(f"  {name}: {status}")

    all_ok = all(results.values())
    print(f"\nRésultat global : {'TOUS LES TESTS PASSENT' if all_ok else 'DES TESTS ONT ÉCHOUÉ'}")
    return all_ok


if __name__ == "__main__":
    run_all_tests()
