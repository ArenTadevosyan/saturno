#include <algorithm>
#include <cctype>
#include <iostream>
#include <string>
#include <vector>

static bool is_token_byte(unsigned char ch) {
    return std::isalnum(ch) || ch == '_' || ch == '-' || ch >= 128;
}

static std::string lower_ascii(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return value;
}

static std::vector<std::string> tokenize(const std::string& text) {
    std::vector<std::string> tokens;
    std::string current;

    for (unsigned char ch : text) {
        if (is_token_byte(ch)) {
            current.push_back(static_cast<char>(ch));
        } else if (!current.empty()) {
            tokens.push_back(lower_ascii(current));
            current.clear();
        }
    }

    if (!current.empty()) {
        tokens.push_back(lower_ascii(current));
    }
    return tokens;
}

int main(int argc, char** argv) {
    std::string text;
    for (int i = 1; i < argc; ++i) {
        if (!text.empty()) {
            text += ' ';
        }
        text += argv[i];
    }

    for (const auto& token : tokenize(text)) {
        std::cout << token << '\n';
    }
    return 0;
}
