import unittest

from app.shein_product_extractor import product_data_quality_warnings


class ProductDataQualityTests(unittest.TestCase):
    def test_complete_product_has_no_warnings(self):
        record = {
            'price': '19.99',
            'main_image': 'https://img.example/item.jpg',
            'images': ['https://img.example/item.jpg'],
            'final_url': 'https://us.shein.com/product-p-123456.html',
        }

        self.assertEqual(product_data_quality_warnings('123456', record), [])

    def test_missing_and_invalid_fields_are_reported_without_rejecting_record(self):
        record = {
            'price': '',
            'main_image': 'data:image/png;base64,abc',
            'images': [],
            'final_url': 'https://us.shein.com/product-p-999999.html',
        }

        self.assertEqual(
            product_data_quality_warnings('123456', record),
            [
                'MISSING_PRICE',
                'INVALID_MAIN_IMAGE_URL',
                'MISSING_GALLERY',
                'PRODUCT_ID_MISMATCH',
            ],
        )

    def test_non_numeric_price_is_reported(self):
        record = {
            'price': 'sale',
            'main_image': '',
            'images': None,
            'final_url': '',
        }

        self.assertEqual(
            product_data_quality_warnings('123456', record),
            ['INVALID_PRICE', 'MISSING_MAIN_IMAGE', 'MISSING_GALLERY'],
        )


if __name__ == '__main__':
    unittest.main()
