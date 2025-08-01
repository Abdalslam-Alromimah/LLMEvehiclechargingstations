import os
import shutil

def move_warning_pdfs():
    # PDFs with warnings from Tinnew_test_pdfs_20250801.log
    warning_pdfs = [
        "data/pdfs/manuals/4617_6206638c-f147-42b4-8853-0a2aaf592482.pdf",
        "data/pdfs/manuals/blink_iq_200_instructionmanual_20191009a-1.pdf",
        "data/pdfs/manuals/EVlink Home Smart_Wiser Home_Device user guide.pdf",
        "data/pdfs/specifications/CHAdeMO protocol.pdf",
        "data/pdfs/user_guides/A general guide on using the Electrify America mobile app.pdf"
    ]
    
    # Optionally include high-warning PDFs from earlier output
    high_warning_pdfs = [
        "data/pdfs/specifications/ISO_15118-1_Standard_Overview.pdf",
        "data/pdfs/manuals/Tesla_Vehicle-Charging_Owners-Manual_2024 Owners_Manual.pdf",
        "data/pdfs/manuals/Gen 3 Wall Connector Manual (3PT2, UK) + Application Note.pdf",
        "data/pdfs/user_guides/EV_Charger_Selection_Guide_2018-01-112.pdf"
    ]
    
    # Combine lists (remove duplicates)
    all_pdfs = list(set(warning_pdfs + high_warning_pdfs))
    
    # Define backup directory
    backup_dir = "data/backup"
    os.makedirs(backup_dir, exist_ok=True)
    
    # Move files to backup directory
    for pdf in all_pdfs:
        if os.path.exists(pdf):
            try:
                shutil.move(pdf, os.path.join(backup_dir, os.path.basename(pdf)))
                print(f"Moved {pdf} to {backup_dir}")
            except Exception as e:
                print(f"Error moving {pdf}: {str(e)}")
        else:
            print(f"File not found: {pdf}")

if __name__ == "__main__":
    move_warning_pdfs()