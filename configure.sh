# ~~ Create upload functionality

echo "Setting up cloud functions..."

FUNCTION="aws s3 cp \$1 s3://loki-llm-data/\$2"
FUNCTION_BULK="aws s3 cp --recursive \$1 s3://loki-llm-data/\$2"

FILE_UL="/bin/loki-upload"
DIR_UL="/bin/loki-upload-dir"

if [ -f /bin/loki-upload ]; then
  echo "The command loki-upload exists and is a regular file in /bin."
else
  echo "$FUNCTION" >> "$FILE_UL"
  chmod +x $FILE_UL
  echo "loki-upload is now avail"
fi

if [ -f /bin/loki-upload-dir ]; then
  echo "The command loki-upload-dir exists and is a regular file in /bin."
else
  echo "$FUNCTION_BULK" >> "$DIR_UL"
  chmod +x $DIR_UL
  echo "loki-upload-dir is now avail"
fi

# ~~ Create docker database
echo "Setting up vector database..."
systemctl start docker
docker context use default
docker pull ankane/pgvector:latest
mkdir -p /var/loki-data
docker run -d --name loki-db -e POSTGRES_PASSWORD=password -v /var/loki-data:/var/lib/postgresql/data -p 5432:5432 ankane/pgvector

# ~~ Closeout
echo "Your localized functions are installed and your database has been started.

You can now proceed with seeding your local data for training purposes or use the model outright.

NOTE:: Docker desktop will not recognize these containers because they were root, therefore cannot use 'default' context."