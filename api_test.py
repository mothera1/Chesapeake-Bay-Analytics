import requests
import pandas as pd
from datetime import datetime

url = "http://datahub.chesapeakebay.net/api.JSON/WaterQuality/WaterQuality/6-29-2014/6-29-2015/0,1/2/12/HUC8/20/23"


response = requests.get(url)


print(response.json())
    
