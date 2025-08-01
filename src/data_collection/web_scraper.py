# src/data_collection/web_scraper.py
"""Web scraping module for domain-specific content collection - IMPROVED VERSION"""
import asyncio
import aiohttp
import logging
from bs4 import BeautifulSoup
from urllib.robotparser import RobotFileParser
from urllib.parse import urljoin, urlparse
from typing import List, Dict, Optional
from dataclasses import dataclass
import time
import traceback

@dataclass
class ScrapedContent:
    url: str
    title: str
    content: str
    metadata: Dict
    timestamp: str

class DomainWebScraper:
    def __init__(self, config: Dict):
        self.config = config
        self.session = None
        self.logger = logging.getLogger(__name__)
        self.rate_limit = config.get('rate_limit', 1.0)  # seconds between requests
        self.max_retries = config.get('max_retries', 3)  # FIX: Add retry configuration
        self.retry_delay = config.get('retry_delay', 2.0)  # FIX: Delay between retries
        
    async def scrape_domain_content(self, urls: List[str]) -> List[ScrapedContent]:
        """Scrape content from provided URLs with rate limiting and error handling"""
        results = []
        
        connector = aiohttp.TCPConnector(
            limit=10,
            limit_per_host=3,  # Limit concurrent connections per host
            ttl_dns_cache=300,  # DNS cache TTL
            use_dns_cache=True,
            keepalive_timeout=30,
            enable_cleanup_closed=True
        )
        
        timeout = aiohttp.ClientTimeout(
            total=60,      # Total timeout increased for slow sites
            connect=10,    # Connection timeout
            sock_read=30,  # Socket read timeout
            sock_connect=10  # Socket connection timeout
        )
        
        headers = {
            'User-Agent': 'Mozilla/5.0 (compatible; DataCollectionBot/1.0)',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
        }
        
        async with aiohttp.ClientSession(
            connector=connector, 
            timeout=timeout,
            headers=headers
        ) as session:
            self.session = session
            
            # Process URLs in batches to respect rate limits
            batch_size = 5
            for i in range(0, len(urls), batch_size):
                batch = urls[i:i + batch_size]
                batch_results = await self._process_batch(batch)
                results.extend(batch_results)
                
                # Rate limiting between batches
                if i + batch_size < len(urls):
                    await asyncio.sleep(self.rate_limit)
        
        self.logger.info(f"Successfully scraped {len(results)} pages from {len(urls)} URLs")
        return results
    
    async def _process_batch(self, urls: List[str]) -> List[ScrapedContent]:
        """Process a batch of URLs concurrently"""
        tasks = []
        for url in urls:
            if await self._check_robots_txt(url):
                tasks.append(self._scrape_with_retry(url))  # FIX: Use retry wrapper
            else:
                self.logger.warning(f"Robots.txt disallows scraping: {url}")
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Filter out exceptions and None results
        valid_results = []
        for i, result in enumerate(results):
            if isinstance(result, ScrapedContent):
                valid_results.append(result)
            elif isinstance(result, Exception):
                # FIX: Improved exception logging with full details
                url = urls[i] if i < len(urls) else "unknown"
                self.logger.error(
                    f"Scraping failed for {url}: {type(result).__name__}: {str(result)}"
                )
                self.logger.debug(f"Full traceback for {url}: {traceback.format_exception(type(result), result, result.__traceback__)}")
        
        return valid_results
    
    async def _scrape_with_retry(self, url: str) -> Optional[ScrapedContent]:
        """FIX: Scrape with retry logic for network failures"""
        last_exception = None
        
        for attempt in range(self.max_retries + 1):
            try:
                result = await self._scrape_single_page(url)
                if result is not None:
                    if attempt > 0:
                        self.logger.info(f"Successfully scraped {url} on attempt {attempt + 1}")
                    return result
                    
            except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError) as e:
                last_exception = e
                if attempt < self.max_retries:
                    delay = self.retry_delay * (2 ** attempt)  # Exponential backoff
                    self.logger.warning(
                        f"Attempt {attempt + 1} failed for {url}: {type(e).__name__}: {str(e)}. "
                        f"Retrying in {delay:.1f}s..."
                    )
                    await asyncio.sleep(delay)
                else:
                    self.logger.error(
                        f"All {self.max_retries + 1} attempts failed for {url}: "
                        f"{type(e).__name__}: {str(e)}"
                    )
            except Exception as e:
                self.logger.error(
                    f"Non-retryable error scraping {url}: {type(e).__name__}: {str(e)}"
                )
                self.logger.debug(f"Full traceback: {traceback.format_exc()}")
                return None
        
        return None
    
    async def _scrape_single_page(self, url: str) -> Optional[ScrapedContent]:
        """Scrape content from a single webpage"""
        try:
            async with self.session.get(url) as response:
                if response.status == 200:
                    html = await response.text()
                elif response.status in [301, 302, 303, 307, 308]:
                    self.logger.warning(f"Redirect {response.status} for {url} -> {response.headers.get('Location', 'unknown')}")
                    return None
                elif response.status == 403:
                    self.logger.warning(f"Access forbidden (403) for {url}")
                    return None
                elif response.status == 404:
                    self.logger.warning(f"Page not found (404) for {url}")
                    return None
                elif response.status >= 500:
                    self.logger.warning(f"Server error {response.status} for {url}")
                    raise aiohttp.ClientResponseError(
                        request_info=response.request_info,
                        history=response.history,
                        status=response.status,
                        message=f"Server error {response.status}"
                    )
                else:
                    self.logger.warning(f"HTTP {response.status} for {url}")
                    return None
                
                content_type = response.headers.get('content-type', '').lower()
                if 'text/html' not in content_type and 'application/xhtml' not in content_type:
                    self.logger.warning(f"Non-HTML content type '{content_type}' for {url}")
                    return None
                
                soup = BeautifulSoup(html, 'html.parser')
                
                # Extract content
                title = self._extract_title(soup)
                content = self._extract_main_content(soup)
                metadata = self._extract_metadata(soup, response.headers)
                
                if content and len(content) > 100:  # Minimum content length
                    return ScrapedContent(
                        url=url,
                        title=title,
                        content=content,
                        metadata=metadata,
                        timestamp=str(int(time.time()))
                    )
                else:
                    self.logger.warning(f"Insufficient content extracted from {url} (length: {len(content) if content else 0})")
                    return None
                    
        except asyncio.TimeoutError as e:
            raise aiohttp.ClientError(f"Timeout accessing {url}: {str(e)}")
        except aiohttp.ClientConnectorError as e:
            raise aiohttp.ClientError(f"Connection error for {url}: {str(e)}")
        except aiohttp.ClientError as e:
            raise
        except Exception as e:
            self.logger.error(f"Unexpected error scraping {url}: {type(e).__name__}: {str(e)}")
            self.logger.debug(f"Full traceback: {traceback.format_exc()}")
            raise
    
    def _extract_title(self, soup: BeautifulSoup) -> str:
        """Extract page title"""
        title_tag = soup.find('title')
        if title_tag:
            title = title_tag.get_text().strip()
            if title:
                return title
        
        # Fallback to h1 tag
        h1_tag = soup.find('h1')
        if h1_tag:
            title = h1_tag.get_text().strip()
            if title:
                return title
        
        og_title = soup.find('meta', property='og:title')
        if og_title and og_title.get('content'):
            return og_title['content'].strip()
        
        twitter_title = soup.find('meta', attrs={'name': 'twitter:title'})
        if twitter_title and twitter_title.get('content'):
            return twitter_title['content'].strip()
        
        return "No title found"
    
    def _extract_main_content(self, soup: BeautifulSoup) -> str:
        """Extract main content from webpage, removing navigation and ads"""
        # Remove unwanted elements
        for element in soup(['script', 'style', 'nav', 'header', 'footer', 'aside', 
                           'noscript', 'iframe', 'form', '.advertisement', '.ads', 
                           '.sidebar', '.menu', '.navigation']):
            element.decompose()
        
        # Try to find main content areas
        content_selectors = [
            'main', 'article', '[role="main"]', '.content', '#content',
            '.post-content', '.entry-content', '.article-content',
            '.page-content', '.text-content', '.body-content'  
        ]
        
        for selector in content_selectors:
            main_content = soup.select_one(selector)
            if main_content:
                text = self._clean_text(main_content.get_text())
                if len(text) > 200:  
                    return text
        
        # Fallback to body content
        body = soup.find('body')
        if body:
            text = self._clean_text(body.get_text())
            if len(text) > 200:
                return text
        
        return ""
    
    def _extract_metadata(self, soup: BeautifulSoup, headers: Dict) -> Dict:
        """Extract metadata from page"""
        metadata = {
            'content_type': headers.get('content-type', ''),
            'last_modified': headers.get('last-modified', ''),
            'content_length': headers.get('content-length', ''),
            'server': headers.get('server', ''),
        }
        
        # Extract meta tags
        for meta in soup.find_all('meta'):
            name = meta.get('name') or meta.get('property')
            content = meta.get('content')
            if name and content:
                metadata[name] = content
        
        try:
            # Language detection
            html_tag = soup.find('html')
            if html_tag and html_tag.get('lang'):
                metadata['language'] = html_tag['lang']
            
            # Word count estimation
            if 'description' in metadata:
                metadata['estimated_word_count'] = len(metadata['description'].split())
                
        except Exception as e:
            self.logger.debug(f"Error extracting additional metadata: {e}")
        
        return metadata
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize extracted text"""
        import re
        
        if not text:
            return ""
        
        # Remove extra whitespace and normalize
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        
        # Split into lines and clean each
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            line = line.strip()
            # FIX: Better filtering of navigation and unwanted content
            if (len(line) > 20 and 
                not re.match(r'^(Home|About|Contact|Privacy|Terms|Copyright)', line, re.IGNORECASE) and
                not re.match(r'^\d+$', line) and  # Skip standalone numbers
                not re.match(r'^[<>@#$%^&*()]+$', line)):  # Skip symbol-only lines
                cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    async def _check_robots_txt(self, url: str) -> bool:
        """Check if URL is allowed by robots.txt"""
        try:
            parsed_url = urlparse(url)
            robots_url = f"{parsed_url.scheme}://{parsed_url.netloc}/robots.txt"
            
            async with self.session.get(robots_url, timeout=aiohttp.ClientTimeout(total=10)) as response:
                if response.status == 200:
                    robots_content = await response.text()
                    
                    # Parse robots.txt content
                    rp = RobotFileParser()
                    rp.set_url(robots_url)
                    
                    # Feed content directly instead of reading from URL
                    lines = robots_content.split('\n')
                    for line in lines:
                        rp.parse_line(line)
                    
                    return rp.can_fetch('*', url)
                else:
                    # If robots.txt is not accessible, assume allowed
                    return True
                    
        except Exception as e:
            # FIX: Log robots.txt access issues but don't block scraping
            self.logger.debug(f"Could not check robots.txt for {url}: {e}")
            return True