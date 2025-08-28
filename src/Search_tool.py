import logging
from typing import List
from googleapiclient.discovery import build
from langchain.schema import Document

class GoogleSearchTool:
    def __init__(self, api_key: str, cse_id: str):
        self.service = build("customsearch", "v1", developerKey=api_key)
        self.cse_id = cse_id

    def search(self, query: str, num_results: int = 5) -> List[Document]:
        if not self.service:
            return []
        res = self.service.cse().list(q=query, cx=self.cse_id, num=num_results).execute()
            
        documents = []
        if 'items' in res:
            for item in res['items']:
                document = Document(
                    page_content=item.get('snippet', 'No snippet available.'),
                    metadata={
                        "source": item.get('displayLink', 'Google Search'),
                        "title": item.get('title', 'No title available.'),
                        "link": item.get('link', 'No link available.'),
                    }
                )
                documents.append(document) 
        return documents