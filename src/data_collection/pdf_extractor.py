# src/data_collection/pdf_extractor.py
"""PDF content extraction with layout preservation - FIXED VERSION"""
import logging
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass
import fitz  # PyMuPDF
import pdfplumber
from PIL import Image
import io

@dataclass
class ExtractedContent:
    text: str
    metadata: Dict
    layout_info: Dict
    source: str
    page_number: int

class PDFExtractor:
    def __init__(self, config: Dict):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
    def extract_from_directory(self, pdf_dir: str) -> List[ExtractedContent]:
        """Extract content from all PDFs in directory"""
        pdf_path = Path(pdf_dir)
        if not pdf_path.exists():
            self.logger.error(f"PDF directory does not exist: {pdf_dir}")
            return []
        
        pdf_files = list(pdf_path.glob("*.pdf"))
        self.logger.info(f"Found {len(pdf_files)} PDF files to process")
        
        all_content = []
        for pdf_file in pdf_files:
            try:
                content = self.extract_with_layout(str(pdf_file))
                all_content.extend(content)
                self.logger.info(f"Extracted {len(content)} pages from {pdf_file.name}")
            except Exception as e:
                self.logger.error(f"Error processing {pdf_file}: {str(e)}")
        
        return all_content
    
    def extract_with_layout(self, pdf_path: str) -> List[ExtractedContent]:
        """Extract text while preserving layout structure"""
        content_list = []
        
        # Use pdfplumber for better layout detection
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages):
                try:
                    # Extract different content types
                    text_content = self._extract_text_blocks(page)
                    tables = self._extract_tables(page)
                    
                    # Combine and structure content
                    structured_content = self._structure_page_content(text_content, tables)
                    
                    if structured_content.strip():
                        layout_info = self._analyze_layout(page)
                        metadata = self._extract_pdf_metadata(pdf, page_num)
                        
                        content_list.append(ExtractedContent(
                            text=structured_content,
                            metadata=metadata,
                            layout_info=layout_info,
                            source=pdf_path,
                            page_number=page_num + 1
                        ))
                        
                except Exception as e:
                    self.logger.warning(f"Error processing page {page_num + 1} of {pdf_path}: {str(e)}")
        
        return content_list
    
    def _extract_text_blocks(self, page) -> List[Dict]:
        """Extract text blocks with positioning information - FIXED VERSION"""
        # FIX: Try to extract words with coordinate information, fall back to simple text if needed
        try:
            words = page.extract_words(keep_blank_chars=True)
        except Exception as e:
            self.logger.warning(f"Failed to extract words with coordinates: {e}")
            # Fallback: extract plain text and create a single block
            plain_text = page.extract_text()
            if plain_text.strip():
                return [{
                    'text': plain_text,
                    'bbox': [0, 0, page.width, page.height],
                    'type': 'paragraph'
                }]
            return []
        
        # Group words into lines and paragraphs
        lines = []
        current_line = []
        last_y = None
        
        # Track words without coordinates for fallback processing
        words_without_coords = []
        
        for word in words:
            # FIX: Safely access coordinate data with fallback handling
            y_pos = word.get('y0')
            
            # If no coordinate data, collect for fallback processing
            if y_pos is None:
                words_without_coords.append(word.get('text', ''))
                continue
            
            # Process words with coordinates normally
            # If significant Y change, start new line
            if last_y is not None and abs(y_pos - last_y) > 5:
                if current_line:
                    lines.append(current_line)
                    current_line = []
            
            current_line.append(word)
            last_y = y_pos
        
        if current_line:
            lines.append(current_line)
        
        # Convert lines to text blocks
        text_blocks = []
        for line in lines:
            if line:
                text = " ".join([word.get('text', '') for word in line])
                bbox = self._calculate_line_bbox(line)
                text_blocks.append({
                    'text': text,
                    'bbox': bbox,
                    'type': 'paragraph'
                })
        
        # FIX: Handle words without coordinates as fallback
        if not text_blocks and words_without_coords:
            # If no positioned text was found but we have text without coordinates
            combined_text = " ".join(filter(None, words_without_coords))
            if combined_text.strip():
                text_blocks.append({
                    'text': combined_text,
                    'bbox': [0, 0, page.width, page.height],
                    'type': 'paragraph'
                })
        
        # FIX: Final fallback - use simple text extraction if all else fails
        if not text_blocks:
            try:
                plain_text = page.extract_text()
                if plain_text and plain_text.strip():
                    text_blocks.append({
                        'text': plain_text,
                        'bbox': [0, 0, page.width, page.height],
                        'type': 'paragraph'
                    })
            except Exception as e:
                self.logger.warning(f"Final fallback text extraction failed: {e}")
        
        return text_blocks
    
    def _extract_tables(self, page) -> List[Dict]:
        """Extract tables from the page"""
        try:
            tables = page.extract_tables()
        except Exception as e:
            self.logger.warning(f"Table extraction failed: {e}")
            return []
            
        table_data = []
        
        for i, table in enumerate(tables):
            if table:
                # Convert table to text representation
                table_text = self._table_to_text(table)
                if table_text.strip():  # Only add non-empty tables
                    table_data.append({
                        'text': table_text,
                        'type': 'table',
                        'index': i
                    })
        
        return table_data
    
    def _structure_page_content(self, text_blocks: List[Dict], tables: List[Dict]) -> str:
        """Combine text blocks and tables into structured content"""
        all_content = text_blocks + tables
        
        # Sort by vertical position if available
        if text_blocks and 'bbox' in text_blocks[0]:
            try:
                all_content.sort(key=lambda x: x.get('bbox', [0, 0, 0, 0])[1])
            except (IndexError, TypeError):
                # If sorting fails, continue without sorting
                pass
        
        # Combine into final text
        content_parts = []
        for item in all_content:
            if item['type'] == 'table':
                content_parts.append(f"\n[TABLE]\n{item['text']}\n[/TABLE]\n")
            else:
                content_parts.append(item['text'])
        
        return "\n".join(content_parts)
    
    def _table_to_text(self, table: List[List]) -> str:
        """Convert table data to readable text format"""
        if not table:
            return ""
        
        try:
            # Find maximum width for each column
            col_widths = []
            for row in table:
                if row:  # Check if row is not None or empty
                    for i, cell in enumerate(row):
                        cell_text = str(cell or "")
                        if i >= len(col_widths):
                            col_widths.append(len(cell_text))
                        else:
                            col_widths[i] = max(col_widths[i], len(cell_text))
            
            # Format table
            formatted_rows = []
            for row in table:
                if row:  # Check if row is not None or empty
                    formatted_cells = []
                    for i, cell in enumerate(row):
                        cell_text = str(cell or "")
                        if i < len(col_widths):
                            formatted_cells.append(cell_text.ljust(col_widths[i]))
                        else:
                            formatted_cells.append(cell_text)
                    if formatted_cells:  # Only add non-empty rows
                        formatted_rows.append(" | ".join(formatted_cells))
            
            return "\n".join(formatted_rows)
        except Exception as e:
            self.logger.warning(f"Table formatting failed: {e}")
            # Fallback: simple concatenation
            try:
                simple_rows = []
                for row in table:
                    if row:
                        row_text = " | ".join(str(cell or "") for cell in row)
                        if row_text.strip():
                            simple_rows.append(row_text)
                return "\n".join(simple_rows)
            except Exception:
                return "[Table extraction failed]"
    
    def _calculate_line_bbox(self, line: List[Dict]) -> List[float]:
        """Calculate bounding box for a line of words"""
        if not line:
            return [0, 0, 0, 0]
        
        try:
            # FIX: Safely extract coordinates with fallbacks
            x0_vals = [word.get('x0', 0) for word in line if word.get('x0') is not None]
            y0_vals = [word.get('y0', 0) for word in line if word.get('y0') is not None]
            x1_vals = [word.get('x1', 0) for word in line if word.get('x1') is not None]
            y1_vals = [word.get('y1', 0) for word in line if word.get('y1') is not None]
            
            if not all([x0_vals, y0_vals, x1_vals, y1_vals]):
                return [0, 0, 0, 0]  # Return default if no valid coordinates
            
            x0 = min(x0_vals)
            y0 = min(y0_vals)
            x1 = max(x1_vals)
            y1 = max(y1_vals)
            
            return [x0, y0, x1, y1]
        except Exception:
            return [0, 0, 0, 0]
    
    def _analyze_layout(self, page) -> Dict:
        """Analyze page layout characteristics"""
        layout_info = {
            'width': getattr(page, 'width', 0),
            'height': getattr(page, 'height', 0),
            'rotation': getattr(page, 'rotation', 0),
        }
        
        # Safely check for images and other features
        try:
            layout_info['has_images'] = bool(page.images)
        except Exception:
            layout_info['has_images'] = False
        
        try:
            layout_info['num_words'] = len(page.extract_words())
        except Exception:
            layout_info['num_words'] = 0
        
        try:
            layout_info['num_tables'] = len(page.extract_tables())
        except Exception:
            layout_info['num_tables'] = 0
        
        return layout_info
    
    def _extract_pdf_metadata(self, pdf, page_num: int) -> Dict:
        """Extract metadata from PDF"""
        metadata = {
            'page_count': len(pdf.pages),
            'page_number': page_num + 1,
        }
        
        # Add PDF metadata if available
        try:
            if hasattr(pdf, 'metadata') and pdf.metadata:
                metadata.update(pdf.metadata)
        except Exception as e:
            self.logger.debug(f"Could not extract PDF metadata: {e}")
        
        return metadata