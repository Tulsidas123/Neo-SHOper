import os
import glob
from typing import List
import pandas as pd
from langchain.schema import Document

class MCPExcelConnector:
    """
    A connector to read and process data from multiple Excel files in a directory.
    It's designed to be compatible with a Model Context Protocol (MCP) by
    abstracting the data source and providing documents in a standardized format.
    """
    def __init__(self, data_dir: str):
        """
        Initializes the connector with the directory containing Excel files.
        Args:
            data_dir (str): The path to the directory with .xlsx files.
        """
        self.data_dir = data_dir
        print(f"[INFO] MCPExcelConnector initialized for directory: {self.data_dir}")

    def get_all_documents(self) -> List[Document]:
        """
        Scans the data directory, reads all Excel files, and converts each row
        into a LangChain Document object.
        Each row's content is concatenated into a single string, and metadata
        about the source file, sheet, and row number is preserved.
        Returns:
            List[Document]: A list of Document objects, one for each row in all Excel files.
        """
        all_docs = []
        excel_files = glob.glob(os.path.join(self.data_dir, "*.xlsx"))

        for file_path in excel_files:
            xls = pd.ExcelFile(file_path)
            for sheet_name in xls.sheet_names:
                df = pd.read_excel(xls, sheet_name=sheet_name)
                df.dropna(how="all", inplace=True)          # Drop rows where all cells are empty

                for index, row in df.iterrows():
                    # Create a coherent string from the row's content
                    page_content = " | ".join([
                        f"{col}: {val}" for col, val in row.dropna().items()
                    ])
                        
                    # Create a Document with content and metadata
                    doc = Document(
                        page_content=page_content,
                        metadata={
                            "source": os.path.basename(file_path),
                            "sheet": sheet_name,
                            "row": index + 2  # Adding 2 for 1-based index + header
                        }
                    )
                    all_docs.append(doc)
        return all_docs
