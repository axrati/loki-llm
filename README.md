# loki-llm
Loki LLM - password cracking large language model


## Methodology
We should consider multiple password types
We'll use KEYs in the finetuning process to generate certain types of passwords.
IE: `<SPECIAL>`, `<ANUMERIC>`, `<ALPHA>`, `<CRYPTO>`

These should cover the general landscape of passwords.

### Step one
#### Run the configure option `AS SUDO!` - this sets the S3 bucket that we push automatically to.
`./configure.sh` (do chmod +x if you have to ~)
If you dont have access to this bucket then you're a sucker and idk why you're reading this. It assumes you have AWS CLI to have access to the AWS account. Uses a specific bucket name

