dataset = [
    {
        "id": 1,
        "source": "안녕하세요.",
        "target": "Hello.",
        "source_lan": "ko",
        "target_lan": "en",
        "valided": True,
        "Insuues": []
    },
    {
        "id": 2,
        "source": "이것은 테스트 문장입니다.",
        "target": "",
        "source_lan": "ko",
        "target_lan": "en",
        "valided": True,
        "Insuues": []
    },
    {
        "id": 3,
        "source": "점심 식사는 맛있었니?",
        "target": "Was lunch delicious?",
        "source_lan": "ko",
        "target_lan": "en",
        "valided": True,
        "Insuues": []
    },
    {
        "id": 4,
        "source": "",
        "target": "Tomorrow's meeting starts at 3 PM.",
        "source_lan": "ko",
        "target_lan": "en",
        "valided": False,
        "Insuues": ["source_language_ratio_error"]
    },
    {
        "id": 5,
        "source": "오늘",
        "target": "The weather is nice today.",
        "source_lan": "ko",
        "target_lan": "en",
        "valided": True,
        "Insuues": []
    }
]

def is_empty(_text):
  if _text == None:
    return True

  clean_str = _text.strip()

  if clean_str == "":
    return True

  return False

def ko_text_count(_text):
  ch_count = 0
  
  for ch in _text:
      if "가" <= ch  <= "힣":
          ch_count += 1


  return ch_count

def en_text_cout(_text):
  
  ch_count = 0
  
  for ch in _text:
      
      if "A" <= ch  <= "Z":
          ch_count += 1
      
      if "a" <= ch  <= "z":
          ch_count += 1

  return ch_count

def ko_text_ratio(_text):
  total_ch_count = 0
  return_ratio = 0.0
  ko_ch_count = ko_text_count(_text)
  en_ch_count = en_text_cout(_text)
  
  total_ch_count = ko_ch_count + en_ch_count
  if total_ch_count == 0:
      return_ratio = 0.0
  else:
      return_ratio =  ko_ch_count / total_ch_count
  
  return return_ratio

def en_text_ratio(_text):
    total_ch_count = 0
    return_ratio = 0.0
    ko_ch_count = ko_text_count(_text)
    en_ch_count = en_text_cout(_text)
    
    total_ch_count = ko_ch_count + en_ch_count
    if total_ch_count == 0:
        return_ratio = 0.0
    else:
        return_ratio =  en_ch_count / total_ch_count
    
    return return_ratio

print(dataset)
print()
print("=============Before Check Pipe Line============")
print()

for record in dataset:
    record["valided"] = True
    record["Insuues"].clear()
    valied_is_empty = False
    valied_is_source_ch_count = False
    valied_is_target_ch_count = False
    valied_is_source_ch_match = False
    valied_is_target_ch_match = False
    valied_is_source_ch_ratio = False
    valied_is_target_ch_ratio = False
    
    if is_empty(record["source"]) == True:
        record["valided"] = False
        record["Insuues"].append("source_empty")
    
    if is_empty(record["target"]) == True:    
        record["valided"] = False
        record["Insuues"].append("target_empty")
    
    
    if ko_text_count(record["source"]) <= 3 :
        record["valided"] = False
        record["Insuues"].append("source_too_short")
    
    if en_text_cout(record["target"]) <= 3 :
        record["valided"] = False
        record["Insuues"].append("target_too_short")    
    
    if ko_text_ratio(record["source"]) <= 0.5:
        record["valided"] = False
        record["Insuues"].append("source_language_ratio_error")
    
    if en_text_ratio(record["target"]) <= 0.5:
        record["valided"] = False
        record["Insuues"].append("target_language_ratio_error")    
    
    if record["valided"] == True:
        record["Insuues"].append("Ok")
        
print(dataset)       
        
        
        
    
    
