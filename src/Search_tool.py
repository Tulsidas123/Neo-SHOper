import logging
from typing import List
from googleapiclient.discovery import build
from langchain.schema import Document

class GoogleSearchTool:
    """
    A tool to perform a Google Custom Search and return the results as Documents.
    """
    def __init__(self, api_key: str, cse_id: str):
        """
        Initializes the tool with Google Custom Search API credentials.
        Args:
            api_key (str): The API key for the Google Custom Search API.
            cse_id (str): The Search Engine ID for the custom search engine.
        """
        self.service = build("customsearch", "v1", developerKey=api_key)
        self.cse_id = cse_id

    def search(self, query: str, num_results: int = 5) -> List[Document]:
        """
        Performs a search query and returns the top results as a list of Documents.
        Args:
            query (str): The search query.
            num_results (int): The number of search results to return.
        Returns:
            List[Document]: A list of Document objects containing search results.
        """
        if not self.service:
            return []
        # logging.info(f"[INFO] Performing Google Search for query: '{query}'")
        res = self.service.cse().list(q=query, cx=self.cse_id, num=num_results).execute()
            
        documents = []
        if 'items' in res:
            for item in res['items']:
                # Create a Document object from each search result
                document = Document(
                    page_content=item.get('snippet', 'No snippet available.'),
                    metadata={
                        "source": item.get('displayLink', 'Google Search'),
                        "title": item.get('title', 'No title available.'),
                        "link": item.get('link', 'No link available.'),
                    }
                )
                documents.append(document)   
        # logging.info(f"[INFO] Found {len(documents)} results from Google Search.")
        return documents