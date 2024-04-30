# Make execution relative from here
cd "$(dirname "$0")"

#loki-upload-dir
cd data/chat_gpt/output
loki-upload-dir w_special_chars raw/chat_gpt/w_special_chars
loki-upload-dir unadded raw/chat_gpt/unadded
cd ..
cd ..
cd open_source/raw
loki-upload-dir seclists raw/open_source/seclists
loki-upload-dir yuqian raw/open_source/yuqian