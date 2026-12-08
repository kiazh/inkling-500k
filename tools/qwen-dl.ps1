$ErrorActionPreference='Continue'
cd C:\Users\kiash\inkling-500k
foreach ($n in '00001-of-00002','00002-of-00002') {
  curl.exe -L --retry 5 --retry-delay 3 -C - -o "models\qwen4\Qwen4-35B-A3B-UD-IQ2_XXS-$n.gguf" "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-$n.gguf" *>> results\raw\qwen-curl.log
}
