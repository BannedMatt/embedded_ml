import joblib
import os
import sys
import subprocess

def load_model(model_path):
    model = joblib.load(model_path)
    return model

def save_to_c_file(code, filename):
    with open(filename, "w") as f:
        f.write(code)

def generate_sigmoid():
    code = """
#include <math.h>

float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}\n
"""
    return code

def generate_linear(coefs, intercept):
    code = "float prediction(float* features, int n_feature) {\n"
    code += f"    float prediction = {intercept}f"

    for i in range(len(coefs)):
        code += f" + (features[{i}] * {coefs[i]}f)"
    code += ";\n"
    code += "    return prediction;\n"
    code += "}\n"

    return code

def generate_logistic(coefs, intercept):
    code = generate_sigmoid()
    code += "float prediction(float* features, int n_feature) {\n"
    code += f"    float prediction = {intercept}f"

    for i in range(len(coefs)):
        code += f" + (features[{i}] * {coefs[i]}f)"
    code += ";\n"
    code += "    return sigmoid(prediction);\n"
    code += "}\n"

    return code

def generate_main_linear(coefs, regression_code):
    n_features = len(coefs)
    code = f"""
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

{regression_code}

int main(int argc, char* argv[]) {{
    if (argc != {n_features + 1}){{
        return -1;
    }}

    float features[{n_features}];
    for (int i = 0; i < {n_features}; ++i) {{
        features[i] = atof(argv[i + 1]);
    }}

    float result = prediction(features, {n_features});
    printf("Prediction: %f\\n", result);

    return 0;
}}
"""
    return code

def compile_c_file(source_file, output_binary):
    try:
        cmd = ["gcc", source_file, "-o", output_binary, "-lm"]
        subprocess.run(cmd, check=True)
        print(f"Run with : ./{output_binary} 0 0 0")
    except subprocess.CalledProcessError as e:
        print(e)

def main():
    model = load_model("regression.joblib")
    coefs = model.coef_
    intercept = model.intercept_
    linear_regression_code = generate_linear(coefs, intercept)
    linear_code = generate_main_linear(coefs, linear_regression_code)
    save_to_c_file(linear_code, "linear.c")
    compile_c_file("linear.c", "linear")
    logistic_regression_code = generate_logistic(coefs, intercept)
    logistic_code = generate_main_linear(coefs, logistic_regression_code)
    save_to_c_file(logistic_code, "logistic.c")
    compile_c_file("logistic.c", "logistic")


if __name__ == "__main__":
    main()