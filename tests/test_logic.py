import unittest
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.processing import chunk_text

class TestProcessing(unittest.TestCase):
    def test_chunking(self):
        text = "a" * 2500
        chunks = chunk_text(text, chunk_size=1000, chunk_overlap=200)
        
        # Expected:
        # Chunk 1: 0-1000
        # Chunk 2: 800-1800 (overlap 200)
        # Chunk 3: 1600-2600 (overlap 200) -> ends at 2500
        
        self.assertEqual(len(chunks), 3)
        self.assertEqual(len(chunks[0]), 1000)
        self.assertEqual(len(chunks[1]), 1000)
        self.assertEqual(len(chunks[2]), 900)

if __name__ == '__main__':
    unittest.main()
