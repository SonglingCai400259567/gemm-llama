# 🎓 Project



By the end of the project, you will be able to:
* Compare the performance of your AI-based code generation with state-of-the-art libraries/compilers.
* Measuring performance of your code using Google Benchmark.


***

## ➕ Cloning the Repository

This step explains how to clone the repository. You will use **`git`**, a version 
control system, to clone the repository and push your code to it. To clone 
the repository, you will need to use the following command:


```
git clone https://github.com/cheshmi/high-performance-compiler-design.git
```

The repository is private, so you may get an 
error when you enter your username and password. To solve this, you will need to 
 zuse a **Personal Access Token (PAT)** instead of your password.


***

## 🚀 Building and running the starter code

This section explains how you can build and run the code on the 
ECE cluster. First, go to where the project is cloned:

```
cd <where/the/repo/is/cloned>
```
All necessary instructions to build and run the code are 
provided in the `build_run.sh` file.
You can open the file using a text editor like `nano` or `vim`, 
e.g., `vim build_run.sh`.  Use the following command to build 
and run the code:

```
bash build_run.sh
```


***


## ✅ Tasks

Please create a directory with your project name. 
You project should generate different versions of gemm, fft, and cholesky
using your AI-based code generation. You should compare the performance of your
work with the provided basedline implementations (see the src directory), naive code and optimized code.
You should measure the performance using Google Benchmark.