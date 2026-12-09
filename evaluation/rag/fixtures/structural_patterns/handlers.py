class BaseHandler:
    def validate(self, data: dict) -> bool:
        return bool(data)


class OrderHandler(BaseHandler):
    def handle(self, data: dict) -> bool:
        return self.validate(data)
