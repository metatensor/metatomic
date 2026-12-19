# Converts a file into a list of bytes, to be used as initializer for a C/C++
# array:
#
#     const unsigned char DATA[] = {
#     #include "file.inc"
#     };
#
# Unlike a byte-by-byte loop, the regular expressions below stay fast for files
# of a few megabytes.
#
# Usage: cmake -DINPUT_FILE=<input> -DOUTPUT_FILE=<output> -P embed-file.cmake

if (NOT CMAKE_SCRIPT_MODE_FILE OR CMAKE_SCRIPT_MODE_DIRECTORY)
    message(FATAL_ERROR "This script is intended to be used with 'cmake -P' and should not be included")
endif()

if (NOT EXISTS "${INPUT_FILE}")
    message(FATAL_ERROR "Input file '${INPUT_FILE}' does not exist")
endif()

file(READ "${INPUT_FILE}" hex HEX)

# 16 bytes (32 hexadecimal digits) per line
string(REPEAT "[0-9a-f]" 32 line_regex)
string(REGEX REPLACE "(${line_regex})" "\\1\n" hex "${hex}")
string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," hex "${hex}")

get_filename_component(basename "${INPUT_FILE}" NAME)
file(WRITE "${OUTPUT_FILE}" "/* Generated from ${basename} by embed-file.cmake. Do not edit. */\n${hex}\n")
