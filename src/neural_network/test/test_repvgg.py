import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
# layout_encoder.py fait "import backbone" : il faut que layout_analysis soit sur le path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "layout_analysis"))

import torch
import torch.nn

# L'import peut échouer à cause de bugs dans les dépendances.
# On capture l'erreur pour que le test puisse s'exécuter et rapporter les problèmes.
try:
    from src.neural_network.layout_analysis.layout_encoder import RepVGG
    IMPORT_OK = True
    IMPORT_ERROR = None
except Exception as e:
    IMPORT_OK = False
    IMPORT_ERROR = e
    RepVGG = None


def import_test():
    """Vérifie que RepVGG peut être importé sans erreur."""
    if IMPORT_OK:
        print("Import de RepVGG : OK")
        return True
    else:
        print(f"ÉCHEC import RepVGG : {type(IMPORT_ERROR).__name__} : {IMPORT_ERROR}")
        return False


def repvgg_instantiation_test():
    """Vérifie que RepVGG peut être instancié (input_dim=64)."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        net = RepVGG(64)
        print("RepVGG instancié avec succès")
        return True
    except Exception as e:
        print(f"ÉCHEC instanciation RepVGG : {type(e).__name__} : {e}")
        return False


def repvgg_forward_test():
    """Teste le forward de RepVGG : entrée (batch, 64, H, W), la shape spatiale doit être préservée."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        net = RepVGG(64)
        x = torch.randn(2, 64, 16, 16)
        out = net.forward(x)
        print(f"RepVGG forward OK, shape de sortie : {tuple(out.shape)} (entrée : {tuple(x.shape)})")
        assert tuple(out.shape) == tuple(x.shape), \
            f"la shape spatiale doit être préservée : {tuple(out.shape)} != {tuple(x.shape)}"
        return True
    except Exception as e:
        print(f"ÉCHEC forward RepVGG : {type(e).__name__} : {e}")
        return False


def repvgg_branches_test():
    """Vérifie chaque branche (3x3, 1x1, identité) : shape préservée."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        net = RepVGG(64)
        x = torch.randn(2, 64, 16, 16)
        c1 = net.channel1(x)
        c2 = net.channel2(x)
        c3 = net.channel3(x)
        print(f"branches : channel1 {tuple(c1.shape)}, channel2 {tuple(c2.shape)}, channel3 {tuple(c3.shape)}")
        for name, c in (("channel1", c1), ("channel2", c2), ("channel3", c3)):
            assert tuple(c.shape) == tuple(x.shape), f"{name} change la shape : {tuple(c.shape)}"
        return True
    except Exception as e:
        print(f"ÉCHEC branches RepVGG : {type(e).__name__} : {e}")
        return False


def repvgg_convs_used_test():
    """Vérifie que les convolutions sont réellement appliquées dans les branches :
    channel1(x) doit valoir bn1(conv1(x)), pas bn1(x)."""
    if not IMPORT_OK:
        print("SKIP (import échoué)")
        return False
    try:
        net = RepVGG(64)
        x = torch.randn(2, 64, 16, 16)
        # comportement attendu : channel1(x) == bn1(conv1(x))
        attendu1 = net.channel1_batchnorm(net.channel1_conv(x))
        obtenu1 = net.channel1(x)
        attendu2 = net.channel2_batchnorm(net.channel2_conv(x))
        obtenu2 = net.channel2(x)
        if torch.equal(obtenu1, net.channel1_batchnorm(x)) or torch.equal(obtenu2, net.channel2_batchnorm(x)):
            print("ÉCHEC : les BN sont appliqués à l'entrée au lieu du résultat des conv "
                  "(les convolutions des branches sont ignorées)")
            return False
        if not (torch.allclose(obtenu1, attendu1) and torch.allclose(obtenu2, attendu2)):
            print("ÉCHEC : channel1/channel2 ne valent pas bn(conv(x))")
            return False
        print("RepVGG : les convolutions des branches sont bien appliquées")
        return True
    except Exception as e:
        print(f"ÉCHEC test conv RepVGG : {type(e).__name__} : {e}")
        return False


def run_all_tests():
    print("=== Tests de RepVGG ===\n")

    results = {}
    results["import"] = import_test()
    print()
    results["repvgg_instantiation"] = repvgg_instantiation_test()
    print()
    results["repvgg_forward"] = repvgg_forward_test()
    print()
    results["repvgg_branches"] = repvgg_branches_test()
    print()
    results["repvgg_convs_used"] = repvgg_convs_used_test()

    print("\n=== Résumé ===")
    for name, ok in results.items():
        status = "OK" if ok else "ÉCHEC"
        print(f"  {name}: {status}")

    all_ok = all(results.values())
    print(f"\nRésultat global : {'TOUS LES TESTS PASSENT' if all_ok else 'DES TESTS ONT ÉCHOUÉ'}")
    return all_ok


if __name__ == "__main__":
    run_all_tests()
