from icrawler.builtin import BingImageCrawler

classes = ["GPU", "CPU", "RAM", "motherboard", "power supply"]

for cls in classes:
    crawler = BingImageCrawler(storage={"root_dir": f"dataset/{cls}"})
    crawler.crawl(keyword=cls, max_num=200)
