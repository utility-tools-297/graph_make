from matplotlib.dates import ConciseDateFormatter

class CustomConciseDateFormatter(ConciseDateFormatter):
    """
    ConciseDateFormatterを拡張し、ゼロ値の部分に上位単位を改行して表示する。
    例：
        年のゼロ → 空文字
        月のゼロ → 月改行年
        日のゼロ → 日改行月
        時間のゼロ → 時間改行月-日
        分のゼロ → そのまま
        秒のゼロ → 秒改行時:分
    """
    def __init__(self, locator, tz=None, formats=None, offset_formats=None,
                 zero_formats=None, show_offset=True, *, usetex=None):
        # デフォルトformats
        default_formats = ['%Y', '%b', '%d', '%H:%M', '%H:%M', '%S.%f']
        
        if formats is None:
            self.formats = default_formats
        else:
            if len(formats) != 6:
                raise ValueError("formats must be a list of 6 format strings")
            self.formats = formats

        # ゼロフォーマットを改行入りで自動生成
        if zero_formats:
            if len(zero_formats) != 6:
                raise ValueError("zero_formats must be a list of 6 format strings")
            self.zero_formats = zero_formats
        else:
            self.zero_formats = [
                '',  # 年のゼロ
                f"{self.formats[1]}\n{self.formats[0]}",  # 月のゼロ
                f"{self.formats[2]}\n{self.formats[1]}",  # 日のゼロ
                f"{self.formats[3]}\n{self.formats[1]}-{self.formats[2]}",  # 時間のゼロ
                self.formats[4],  # 分のゼロ
                f"{self.formats[5]}\n{self.formats[3]}"  # 秒のゼロ
            ]
        
        super().__init__(locator, tz=tz, formats=self.formats,
                         zero_formats=self.zero_formats,
                         offset_formats=offset_formats,
                         show_offset=show_offset, usetex=usetex)