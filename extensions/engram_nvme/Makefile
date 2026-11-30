# SPDX-License-Identifier: Apache-2.0
CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -fPIC -shared -pthread -Wall -Wextra
LDFLAGS ?= -ldl
TARGET ?= libengram_nvme.so

all: $(TARGET)

$(TARGET): engram_nvme.cpp
	$(CXX) $(CXXFLAGS) $< $(LDFLAGS) -o $@

clean:
	rm -f $(TARGET)

.PHONY: all clean
