import re
from collections import defaultdict
import os

def analyze_pdf_warnings(log_file_path, warning_threshold=10):
    # Initialize dictionary to store warning counts per PDF
    warning_counts = defaultdict(int)
    current_pdf = None
    warning_pattern = re.compile(r"WARNING - \[pdfinterp\.py:\d+\] - Cannot set (gray stroke|gray non-stroke) color because /'(.*?)' is an invalid float value")
    
    # Read log file
    with open(log_file_path, 'r', encoding='utf-8') as f:
        for line in f:
            # Identify current PDF being processed
            if "Processing PDF" in line:
                match = re.search(r"data\\pdfs\\.*?\.pdf", line)
                if match:
                    current_pdf = match.group(0)
            # Count warnings for the current PDF
            if warning_pattern.search(line) and current_pdf:
                warning_counts[current_pdf] += 1
    
    # Print results
    print(f"PDFs with Warnings (Threshold: {warning_threshold}):")
    high_warning_pdfs = []
    for pdf, count in sorted(warning_counts.items(), key=lambda x: x[1], reverse=True):
        print(f"{pdf}: {count} warnings")
        if count > warning_threshold:
            high_warning_pdfs.append((pdf, count))
    
    # Suggest further analysis for high-warning PDFs
    print("\nRecommended for Further Analysis (High Warning Count):")
    for pdf, count in high_warning_pdfs:
        print(f"- {pdf}: {count} warnings")
    
    return high_warning_pdfs

if __name__ == "__main__":
    log_file = "logs/Tin_test_pdfs_20250801.log"  # Replace with your log file path
    high_warning_pdfs = analyze_pdf_warnings(log_file)