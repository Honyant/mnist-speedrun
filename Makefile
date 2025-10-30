NVCC ?= nvcc
TARGET := mnist_speedrun
SRC := mnist_speedrun.cu

ARCHS := -gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=sm_90
CXXFLAGS := -O3 -use_fast_math -Xptxas=-O3 -std=c++17

all: $(TARGET)

$(TARGET): $(SRC)
	$(NVCC) $(CXXFLAGS) $(ARCHS) $< -o $@

run: $(TARGET)
	./$(TARGET)

clean:
	rm -f $(TARGET)

