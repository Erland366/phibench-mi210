#!/bin/bash
# Look at one message (or a range) of a trace chat, read-only.
#
#   ./scripts/check_samples.sh [erland|zhonghang] [TURN|FROM-TO] [CHAT] [RECORD_ID]
#   ./scripts/check_samples.sh [erland|zhonghang] chats [RECORD_ID]      # list a record's chats
#
#   TURN     one turn (5) or a range (60-65); default 5
#   CHAT     chat number (02) or file name; default 01 (the main chat)
#   RECORD   record id; default the one set below for each source
#   RAW=1    show encrypted Codex tokens in full (by default they are shortened to <encrypted N chars>)
#
# Examples
#   ./scripts/check_samples.sh zhonghang 2                                   handoff message
#   ./scripts/check_samples.sh zhonghang 63 01 2026-07-14-019f5f83-f1        spawn_agent with an encrypted message
#   ./scripts/check_samples.sh zhonghang chats 2026-07-14-019f5f83-f1        its helper chats
#   ./scripts/check_samples.sh zhonghang 0-6 02 2026-07-14-019f5f83-f1       the helper's chat: forked history, "Continue"

WHICH_TRACES=${1:-"erland"}
TURN_NUMBER=${2:-5}
CHAT=${3:-01}

# the folders come from this machine's named roots (README, Setup): RESULTS and INCOMING in specs/local-roots.json
ROOTS_FILE=${PHIBENCH_ROOTS:-$(dirname "$0")/../specs/local-roots.json}
root() {
	local v
	v=$(jq -r --arg k "$1" '.[$k] // empty' "$ROOTS_FILE" 2>/dev/null)
	if [ -z "$v" ]; then
		echo "$1 is not set in $ROOTS_FILE; add it (see specs/local-roots.example.json)" >&2
		exit 1
	fi
	echo "$v"
}

ERLAND_RECORD=2026-11-25-qwen-code-causal-delivery-vclock-1
# ZHONGHANG_RECORD=2026-07-15-019f6564-f1
ZHONGHANG_RECORD=2026-09-20-01a0bd93-f1

# keep each string readable: shorten encrypted Codex tokens unless RAW=1
SHORTEN='walk(if type == "string" then gsub("(?<t>gAAAAA[A-Za-z0-9_=-]{40,})"; "<encrypted \(.t | length) chars>") else . end)'
[ "${RAW:-0}" = "1" ] && SHORTEN='.'

if [ "$WHICH_TRACES" = "erland" ]; then
	ROOT=$(root RESULTS)/rsi-traces/records || exit 1
	DEFAULT_RECORD=$ERLAND_RECORD
	SUBDIR=conversation/chats
	READ="cat"
	EXT=jsonl
elif [ "$WHICH_TRACES" = "zhonghang" ]; then
	ROOT=$(root INCOMING)/prima-codex-0.1-extracted/prima-codex-system-dataset-0.1/records || exit 1
	DEFAULT_RECORD=$ZHONGHANG_RECORD
	SUBDIR=chats
	READ="zstd -dc"
	EXT=jsonl.zst
else
	echo "usage: $0 [erland|zhonghang] [TURN|FROM-TO|chats] [CHAT] [RECORD_ID]" >&2
	exit 1
fi

if [ "$TURN_NUMBER" = "chats" ]; then
	R=$ROOT/${3:-$DEFAULT_RECORD}
	jq -r '.conversation.chats[] | "\(.n)\t\(.messages) messages\t\(.file)\t\(.name)"' "$R/record.json"
	exit 0
fi

R=$ROOT/${4:-$DEFAULT_RECORD}
CHATS=$R/$SUBDIR
# the chat file: a number (02) matches 02-*.EXT; anything else is taken as the file name
if [[ "$CHAT" =~ ^[0-9]+$ ]]; then
	FILE=$(ls "$CHATS"/$(printf '%02d' $((10#$CHAT)))-*."$EXT" 2>/dev/null | head -1)
else
	FILE=$CHATS/$CHAT
fi
if [ ! -f "$FILE" ]; then
	echo "no chat $CHAT in $CHATS; list them with: $0 $WHICH_TRACES chats ${4:-}" >&2
	exit 1
fi
if ! [[ "$TURN_NUMBER" =~ ^[0-9]+(-[0-9]+)?$ ]]; then
	echo "TURN must be a number (5) or a range (60-65), or the word chats" >&2
	exit 1
fi

FROM=${TURN_NUMBER%-*}
TO=${TURN_NUMBER#*-}
$READ "$FILE" | jq --argjson a "$FROM" --argjson b "$TO" "select(.turn >= \$a and .turn <= \$b) | $SHORTEN"
