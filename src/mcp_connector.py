import os
import glob
from typing import List
import pandas as pd
from langchain.schema import Document

class MCPExcelConnector:
    def __init__(self, data_dir: str):
        self.data_dir = data_dir
        print(f"[INFO] MCPExcelConnector initialized for directory: {self.data_dir}")
        
    def get_all_documents(self) -> List[Document]:
        all_docs = []
        excel_files = glob.glob(os.path.join(self.data_dir, "*.xlsx"))
        for file_path in excel_files:
            xls = pd.ExcelFile(file_path)
            for sheet_name in xls.sheet_names:
                df = pd.read_excel(xls, sheet_name=sheet_name)
                df.dropna(how="all", inplace=True) 
                for index, row in df.iterrows():
                    page_content = " | ".join([f"{col}: {val}" for col, val in row.dropna().items()])
                    doc = Document(
                        page_content=page_content,
                        metadata={"source": os.path.basename(file_path), "sheet": sheet_name, "row": index + 2  }
                    )
                    all_docs.append(doc)
        return all_docs
