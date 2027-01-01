"""Exercise DocumentGPT's real upload lifecycle, without paid APIs or a UI."""
import ast
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "Streamlit/pages/01_DocumentGPT.py"

class Upload(io.BytesIO):
    def __init__(self, name, content):
        super().__init__(content)
        self.name = name

def make_embed_file(*, fail=False):
    loaded_paths = []
    cache_paths = []

    class FileLoader:
        def __init__(self, path):
            self.path = Path(path).resolve()
            loaded_paths.append(self.path)

        def load_and_split(self, text_splitter):
            content = self.path.read_bytes()
            if fail:
                raise RuntimeError("Synthetic parser failure")
            return [content]

    class FileStore:
        def __init__(self, path):
            directory = Path(path).resolve()
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "test-marker").write_bytes(b"synthetic")
            cache_paths.append(directory)

    class VectorStore:
        @staticmethod
        def from_documents(docs, embeddings):
            return SimpleNamespace(as_retriever=lambda: tuple(docs))

    # Only skip external package initialization/decorators: actual file handling
    # and the function body under test execute exactly as defined in the page.
    node = next(n for n in ast.parse(PAGE.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "embed_file")
    node.decorator_list = []
    namespace = dict(
        Path=Path, TemporaryDirectory=TemporaryDirectory,
        LocalFileStore=FileStore, UnstructuredFileLoader=FileLoader,
        CharacterTextSplitter=SimpleNamespace(from_tiktoken_encoder=lambda **kw: None),
        OpenAIEmbeddings=lambda: object(),
        CacheBackedEmbeddings=SimpleNamespace(from_bytes_store=lambda *args: object()),
        FAISS=VectorStore,
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(PAGE), "exec"), namespace)
    return namespace["embed_file"], loaded_paths, cache_paths

class DocumentStorageTests(unittest.TestCase):
    def setUp(self):
        self.scratch = TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        old = Path.cwd()
        os.chdir(self.scratch.name)
        self.addCleanup(os.chdir, old)
        Path(".cache/files").mkdir(parents=True)

    def test_same_name_uploads_have_separate_temporary_storage(self):
        embed, paths, caches = make_embed_file()
        self.assertEqual(embed(Upload("notes.txt", b"first")), (b"first",))
        self.assertEqual(embed(Upload("notes.txt", b"second")), (b"second",))
        self.assertNotEqual(paths[0].parent, paths[1].parent)
        self.assertNotEqual(caches[0], caches[1])
        self.assertFalse(any(p.exists() for p in paths + caches))

    def test_supported_suffixes_are_retained_for_the_loader(self):
        embed, paths, caches = make_embed_file()
        for name, suffix in [("report.PDF", ".pdf"), ("report.txt", ".txt"), ("draft.docx", ".docx")]:
            self.assertEqual(embed(Upload(name, b"sample")), (b"sample",))
            self.assertEqual(paths[-1].suffix.lower(), suffix)
        self.assertFalse(any(p.exists() for p in paths + caches))

    def test_temporary_storage_is_removed_when_parser_fails(self):
        embed, paths, caches = make_embed_file(fail=True)
        with self.assertRaisesRegex(RuntimeError, "Synthetic parser failure"):
            embed(Upload("notes.txt", b"sample"))
        self.assertEqual(len(paths), 1)
        self.assertFalse(any(p.exists() for p in paths + caches))

    def test_unsupported_document_type_is_rejected_before_loading(self):
        embed, paths, caches = make_embed_file()
        with self.assertRaises(ValueError):
            embed(Upload("image.png", b"sample"))
        self.assertEqual(paths, [])
        self.assertEqual(caches, [])

if __name__ == "__main__":
    unittest.main()
