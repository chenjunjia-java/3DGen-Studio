from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import torch


def _find_repo_root(start: Path) -> Path:
    p = start.resolve()
    for _ in range(12):
        if (p / "application").exists():
            return p
        if p.parent == p:
            break
        p = p.parent
    raise RuntimeError("Cannot locate repo root containing 'application/'")


class TestSelectGuidanceLoss(unittest.TestCase):
    def setUp(self) -> None:
        repo_root = _find_repo_root(Path(__file__))
        # threestudio lives inside application/Scripts/algorithm/DS3D/
        ds3d_root = repo_root / "application" / "Scripts" / "algorithm" / "DS3D"
        if str(ds3d_root) not in sys.path:
            sys.path.insert(0, str(ds3d_root))

        from threestudio.systems.utils import select_guidance_loss

        self._fn = select_guidance_loss

    def test_vsd_priority_over_sds(self) -> None:
        """AC1: when both loss_vsd and loss_sds exist, loss_vsd must be chosen."""
        loss_dict = {
            "loss_vsd": torch.tensor(0.5),
            "loss_sds": torch.tensor(1.2),
            "extra_key": torch.tensor(0.0),
        }
        loss, ltype = self._fn(loss_dict)
        self.assertEqual(ltype, "vsd")
        self.assertTrue(torch.isclose(loss, torch.tensor(0.5)))

    def test_vsd_only(self) -> None:
        """VSD mode: only loss_vsd present."""
        loss_dict = {"loss_vsd": torch.tensor(0.7)}
        loss, ltype = self._fn(loss_dict)
        self.assertEqual(ltype, "vsd")
        self.assertTrue(torch.isclose(loss, torch.tensor(0.7)))

    def test_sds_fallback(self) -> None:
        """AC2 / SDS-only: loss_sds returned when no loss_vsd."""
        loss_dict = {"loss_sds": torch.tensor(1.5)}
        loss, ltype = self._fn(loss_dict)
        self.assertEqual(ltype, "sds")
        self.assertTrue(torch.isclose(loss, torch.tensor(1.5)))

    def test_guidance_type_vs_vsd_match(self) -> None:
        """guidance_type='vsd' + loss_vsd present → no warning."""
        loss_dict = {"loss_vsd": torch.tensor(0.3)}
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self._fn(loss_dict, guidance_type="vsd")
        self.assertEqual(len(w), 0)

    def test_guidance_type_vs_sds_match(self) -> None:
        """guidance_type='sds' + loss_sds present → no warning."""
        loss_dict = {"loss_sds": torch.tensor(0.9)}
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self._fn(loss_dict, guidance_type="sds")
        self.assertEqual(len(w), 0)

    def test_guidance_type_mismatch_warns(self) -> None:
        """Mismatch between guidance_type and selected loss emits UserWarning (AC3)."""
        loss_dict = {"loss_vsd": torch.tensor(0.1), "loss_sds": torch.tensor(0.2)}
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self._fn(loss_dict, guidance_type="sds")
        self.assertEqual(len(w), 1)
        self.assertTrue(issubclass(w[0].category, UserWarning))
        self.assertIn("'sds'", str(w[0].message))

    def test_guidance_type_none_no_warning(self) -> None:
        """guidance_type=None → never warns."""
        loss_dict = {"loss_vsd": torch.tensor(0.2)}
        import warnings

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            self._fn(loss_dict, guidance_type=None)
        self.assertEqual(len(w), 0)

    def test_missing_all_losses_raises(self) -> None:
        """Neither loss_vsd nor loss_sds → RuntimeError."""
        loss_dict = {"some_other_loss": torch.tensor(1.0)}
        with self.assertRaisesRegex(RuntimeError, "none of the expected"):
            self._fn(loss_dict)

    def test_gradients_preserved(self) -> None:
        """Selected loss tensor retains gradients (not detached)."""
        loss_dict = {"loss_vsd": torch.tensor(0.5, requires_grad=True)}
        loss, ltype = self._fn(loss_dict)
        self.assertTrue(loss.requires_grad)
        self.assertEqual(ltype, "vsd")

    def test_extension_point_new_loss(self) -> None:
        """AC3 extension: adding a new branch before SDS is straightforward.

        Simulate a future 'loss_refine' key — it should NOT be chosen by
        the current implementation (it would fall through to loss_sds).
        This documents the extension contract.
        """
        loss_dict = {
            "loss_refine": torch.tensor(99.0),
            "loss_sds": torch.tensor(1.0),
        }
        loss, ltype = self._fn(loss_dict)
        self.assertEqual(ltype, "sds")
        self.assertTrue(torch.isclose(loss, torch.tensor(1.0)))


if __name__ == "__main__":
    unittest.main()
