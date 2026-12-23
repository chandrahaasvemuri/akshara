"""
postprocess.py — OCR result parsing and unique text file saving utilities.
"""

import os
import re
import time


class OCRParser:
    """Extracts plain text lines from varied PaddleOCR output structures (dicts, lists, result objects)."""
    __slots__ = ()
    TEXT_KEYS      = {'rec_texts', 'texts', 'text'}
    CONTAINER_KEYS = ('res', 'result', 'results')

    @staticmethod
    def parse(results):
        """Iteratively traverse nested OCR outputs and return (joined_text, line_count)."""
        if not results:
            return ('', 0)
        extracted_lines = []

        stack = [results]
        while stack:
            item = stack.pop()
            if item is None:
                continue

            if isinstance(item, dict):
                for key in OCRParser.TEXT_KEYS:
                    if key in item:
                        val = item[key]
                        if isinstance(val, str) and (text_stripped := val.strip()):
                            extracted_lines.append(text_stripped)
                        elif isinstance(val, (list, tuple)):
                            for chunk in reversed(val):
                                if isinstance(chunk, str) and (chunk_stripped := chunk.strip()):
                                    extracted_lines.append(chunk_stripped)
                                else:
                                    stack.append(chunk)
                for key in OCRParser.CONTAINER_KEYS:
                    if key in item:
                        stack.append(item[key])

            elif isinstance(item, (list, tuple)):
                if (
                    len(item) == 2
                    and isinstance(item[1], (list, tuple))
                    and len(item[1]) >= 1
                    and isinstance(item[1][0], str)
                ):
                    if text_stripped := item[1][0].strip():
                        extracted_lines.append(text_stripped)
                else:
                    for child in reversed(item):
                        stack.append(child)
            else:
                result_json = getattr(item, 'json', None)
                if callable(result_json):
                    try:
                        stack.append(result_json())
                    except (TypeError, ValueError):
                        pass
                elif isinstance(result_json, dict):
                    stack.append(result_json)

                for attribute in ('rec_texts', 'texts', 'text', 'res'):
                    if hasattr(item, attribute):
                        val = getattr(item, attribute)
                        if isinstance(val, str) and (text_stripped := val.strip()):
                            extracted_lines.append(text_stripped)
                        else:
                            stack.append(val)

        return ('\n'.join(extracted_lines), len(extracted_lines))


class FileManager:
    """Sanitizes filenames and persists OCR text output without overwriting existing files."""
    __slots__ = ()
    INVALID_FILENAME_CHARS = '<>:"/\\|?*\r\n\t'

    @staticmethod
    def sanitize_filename(value):
        """Strip illegal filesystem characters and cap filename length at 80 chars."""
        value = re.sub('\\s+', '_', value.strip())
        value = ''.join(
            c for c in value
            if c not in FileManager.INVALID_FILENAME_CHARS and (c.isalnum() or c in '_-')
        )
        return re.sub('_+', '_', value).strip(' ._-')[:80] or 'ocr_output'

    @staticmethod
    def get_unique_path(directory, filename):
        """Generate a non-colliding .txt file path in directory."""
        path = os.path.join(directory, f'{filename}.txt')
        if not os.path.exists(path):
            return path
        for counter in range(1, 1000):
            path = os.path.join(directory, f'{filename}_{counter:03d}.txt')
            if not os.path.exists(path):
                return path
        return os.path.join(directory, f'{filename}_{time.time_ns()}.txt')

    @staticmethod
    def save(text, directory):
        """Save recognized text to a .txt file named after a detected code or first 3 lines."""
        if not text.strip():
            return None
        match = re.search('[A-Z0-9]{4}\\s+[A-Z0-9]{3}\\s+[A-Z0-9]{3}', text.upper())
        filename_source = (
            match.group(0) if match
            else '_'.join([line.strip() for line in text.splitlines() if line.strip()][:3])
        )
        filename = FileManager.sanitize_filename(filename_source)
        path     = FileManager.get_unique_path(directory, filename)
        with open(path, 'w', encoding='utf-8') as output_file:
            output_file.write(text)
        return path
