import tempfile
import unittest
from pathlib import Path

from dimensional_memory_final import DimensionalMemoryFinal


class DimensionalMemoryFinalTests(unittest.TestCase):
    """Valida recuperação, metadados e casos-limite da interface estável."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        docstore = Path(self.temp_dir.name) / "memory.bin"
        records = [
            {
                "id": "A1",
                "text": "A máquina Atlas usa fluido V7 e calibração AX-42.",
                "recurrence": 3,
            },
            {
                "id": "O1",
                "text": "A máquina Orion usa fluido A2 e calibração OR-11.",
                "recurrence": 2,
            },
            {
                "id": "N1",
                "text": "A máquina Nexus usa fluido N9.",
                "recurrence": 999,
            },
        ]
        self.memory = DimensionalMemoryFinal(docstore).fit(records)

    def tearDown(self):
        # Fecha os mmaps antes de o Windows remover o diretório temporário.
        self.memory.close()
        self.temp_dir.cleanup()

    def test_search_returns_the_exact_record_first(self):
        hits = self.memory.search("Qual é a calibração da máquina Atlas?", k=2)

        self.assertTrue(hits)
        self.assertEqual("A1", hits[0]["id"])
        self.assertIn("AX-42", hits[0]["text"])

    def test_unknown_terms_return_no_results(self):
        self.assertEqual([], self.memory.search("zephyr quasar", k=3))

    def test_word_info_exposes_dimension_and_relations(self):
        info = self.memory.word_info("Atlas", top=5)

        self.assertIsNotNone(info["dimension"])
        self.assertGreater(info["frequency"], 0)
        self.assertTrue(info["before"] or info["after"])

    def test_recurrence_is_clamped_to_one_byte(self):
        hit = self.memory.search("Nexus", k=1)[0]

        self.assertEqual(255, hit["recurrence"])


if __name__ == "__main__":
    unittest.main()
