def main():
    print("testfunc 에서 main함수가 호출되었음")
    add(3,4)
    print("testfunc 에서 main함수가 호출되어서 함수가 실행되었음")


def add(a,b):
    print("add(a,b)")
    return (a+b)


if __name__ == "__main__":
    main()
