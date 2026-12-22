#!/bin/zsh
cd "$(dirname "$0")" || exit 1
export PATH="$PATH:/opt/homebrew/bin:/usr/local/bin:$HOME/.pyenv/shims"
for exe in "$(command -v python3)" "$HOME/.pyenv/shims/python3" /opt/homebrew/bin/python3 /usr/local/bin/python3 /usr/bin/python3; do
  if [[ -x "$exe" ]] && "$exe" -c 'import PIL' 2>/dev/null; then
    exec "$exe" render.py
  fi
done
echo "Python 3 with Pillow is required. See README.txt."
exit 1
